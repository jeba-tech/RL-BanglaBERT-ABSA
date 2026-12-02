"""Shared utilities: labels, seeding, data loading, datasets and metrics.

Every experiment script imports from here so that all models are trained and
evaluated with exactly the same data handling and the same metric definitions.
"""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import Dataset

ASPECTS = ["ambiance", "cleanliness", "food_quality", "price", "service"]
SENTIMENTS = ["negative", "neutral", "positive"]
ASPECT2ID = {a: i for i, a in enumerate(ASPECTS)}
SENT2ID = {s: i for i, s in enumerate(SENTIMENTS)}
NUM_ASPECTS = len(ASPECTS)
NUM_SENTIMENTS = len(SENTIMENTS)

# Backbones are defined in experiments.py. NOTE: "sagorsarker/bangla-bert-base" is
# Sagor Sarker's Bangla-BERT (2020). It is NOT the BanglaBERT of Bhattacharjee et al.
# (Findings of NAACL 2022), which is "csebuetnlp/banglabert". Cite the one you use.


# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 (DataLoader API)
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def write_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def load_splits(data_dir: str) -> dict:
    """Load the clean splits and the (v2, leak-free) perturbed splits.

    data_dir is the repository's ``data/`` folder.
    """
    p = os.path.join(data_dir, "processed_data")
    a = os.path.join(data_dir, "adversarial_v2")
    splits = {
        "train": read_csv(os.path.join(p, "train.csv")),
        "val": read_csv(os.path.join(p, "val.csv")),
        "test": read_csv(os.path.join(p, "test.csv")),
        "adv_train": read_csv(os.path.join(a, "adv_train.csv")),
        "adv_val": read_csv(os.path.join(a, "adv_val.csv")),
        "adv_test": read_csv(os.path.join(a, "adv_test.csv")),
    }
    for name, df in splits.items():
        df["text"] = df["text"].astype(str)
        df["aspect_id"] = df["aspect"].map(ASPECT2ID).astype(int)
        df["sentiment_id"] = df["sentiment"].map(SENT2ID).astype(int)
        df["is_adversarial"] = name.startswith("adv_")
    return splits


def get_text_normalizer(backbone: str):
    """Return the text normalizer a backbone requires, or None.

    csebuetnlp/banglabert was pre-trained on text normalised with the authors'
    pipeline, and its model card requires the same normalisation before
    tokenising. The package is CC BY-NC-SA, so it is installed, not bundled:
        pip install git+https://github.com/csebuetnlp/normalizer
    """
    from experiments import NEEDS_NORMALIZER

    if backbone not in NEEDS_NORMALIZER:
        return None
    try:
        from normalizer import normalize
    except ImportError as e:
        raise SystemExit(f"{backbone} needs the csebuetnlp text normalizer: "
                         "pip install git+https://github.com/csebuetnlp/normalizer") from e
    return normalize


def normalize_splits(splits: dict, normalize) -> dict | None:
    """Normalise the text of every split in place (labels and ids are untouched).

    Perturbations were generated on the raw text; normalisation is a model-input
    step, applied identically to clean and perturbed text."""
    if normalize is None:
        return None
    total = changed = 0
    for df in splits.values():
        new = df["text"].map(lambda t: normalize(t))
        changed += int((new != df["text"]).sum())
        total += len(df)
        df["text"] = new.astype(str)
    return {"name": "csebuetnlp/normalizer (default settings)", "module": getattr(normalize, "__module__", None),
            "changed_texts": changed, "total_texts": total}


class EncodedDataset(Dataset):
    """Pre-tokenised dataset; padding is done per batch by ``make_collate``.

    Dynamic padding is numerically equivalent to padding to 128 (padding
    positions are masked out) but several times faster, because the longest
    review is only ~34 word-pieces.
    """

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 128):
        enc = tokenizer(df["text"].tolist(), truncation=True, max_length=max_length)
        self.input_ids = enc["input_ids"]
        self.aspect = df["aspect_id"].to_numpy(dtype=np.int64)
        self.sentiment = df["sentiment_id"].to_numpy(dtype=np.int64)
        self.is_adv = df["is_adversarial"].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i):
        return (self.input_ids[i], self.aspect[i], self.sentiment[i], self.is_adv[i])


def make_collate(pad_id: int):
    def collate(items):
        n = len(items)
        max_len = max(len(x[0]) for x in items)
        ids = torch.full((n, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((n, max_len), dtype=torch.long)
        for i, (seq, _, _, _) in enumerate(items):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "aspect_label": torch.tensor([x[1] for x in items], dtype=torch.long),
            "sentiment_label": torch.tensor([x[2] for x in items], dtype=torch.long),
            "is_adversarial": torch.tensor([x[3] for x in items], dtype=torch.float),
        }

    return collate


def make_loader(df, tokenizer, batch_size, shuffle, seed=None, num_workers=2, max_length=128):
    from torch.utils.data import DataLoader

    ds = EncodedDataset(df, tokenizer, max_length=max_length)
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=make_collate(tokenizer.pad_token_id),
    )
    if shuffle:
        kwargs["generator"] = make_generator(seed)
    if num_workers > 0:
        kwargs["worker_init_fn"] = seed_worker
    return DataLoader(ds, **kwargs)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def classification_metrics(a_true, a_pred, s_true, s_pred) -> dict:
    """All metrics used in the paper, with explicit definitions.

    joint_acc        : fraction of samples where BOTH aspect and sentiment are
                       correct (the primary metric).
    joint_macro_f1   : macro-F1 over the 15 joint (aspect, sentiment) classes
                       that occur in the gold labels. Appropriate because the
                       data are class-imbalanced.
    avg_weighted_f1  : mean of aspect weighted-F1 and sentiment weighted-F1.
                       This is the metric the first version of the paper called
                       "F1"; it is NOT a joint metric, which is why it was
                       higher than joint accuracy. Kept only for comparison.
    """
    a_true, a_pred = np.asarray(a_true), np.asarray(a_pred)
    s_true, s_pred = np.asarray(s_true), np.asarray(s_pred)
    j_true = a_true * NUM_SENTIMENTS + s_true
    j_pred = a_pred * NUM_SENTIMENTS + s_pred
    labels = sorted(set(j_true.tolist()))
    a_wf1 = f1_score(a_true, a_pred, average="weighted", zero_division=0)
    s_wf1 = f1_score(s_true, s_pred, average="weighted", zero_division=0)
    return {
        "n": int(len(a_true)),
        "joint_acc": float(np.mean((a_true == a_pred) & (s_true == s_pred))),
        "aspect_acc": float(np.mean(a_true == a_pred)),
        "sentiment_acc": float(np.mean(s_true == s_pred)),
        "joint_macro_f1": float(f1_score(j_true, j_pred, labels=labels, average="macro", zero_division=0)),
        "aspect_macro_f1": float(f1_score(a_true, a_pred, average="macro", zero_division=0)),
        "sentiment_macro_f1": float(f1_score(s_true, s_pred, average="macro", zero_division=0)),
        "avg_weighted_f1": float((a_wf1 + s_wf1) / 2.0),
    }


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
