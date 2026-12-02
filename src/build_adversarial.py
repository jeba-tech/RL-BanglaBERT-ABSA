"""Build the leak-free perturbed (adversarial) datasets, version 2.

Why v2: in v1 every adversarial sample was generated from train.csv, all 520
were used to train RL-BanglaBERT, and a 500-row subset of those same rows was
then reported as the "adversarial test set" (and used to pick checkpoints).

v2 produces three disjoint sets:
  adv_train.csv : perturbations of TRAIN reviews  -> used only for training
                  (RL-BanglaBERT and the augmentation controls).
  adv_val.csv   : perturbations of VAL reviews    -> used only for checkpoint
                  selection / early stopping.
  adv_test.csv  : perturbations of TEST reviews   -> used only for the final
                  evaluation. Never seen during training or model selection.

adv_test has up to K=8 perturbations per test review (2 per method; fewer when
a review has no word that a method may touch, see perturb.py). This gives:
  * random-perturbation accuracy (all 8 x n rows),
  * per-method accuracy,
  * worst-of-K accuracy: a review counts as correct only if the model is right
    on ALL of its perturbations. This is model-dependent (an attacker who
    can try K perturbations), i.e. a genuinely adversarial measure.

The perturbations are constrained EDA (see perturb.py): deletion and insertion
only touch label-neutral function words, swaps stay inside one clause and never
move a negation. An audit below checks every generated sentence: each clause
must keep exactly the same label-bearing words as in the original review.

Usage (from the repository root):
    python src/build_adversarial.py --data_dir data
"""
import argparse
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_csv, save_json, sha256_of, write_csv  # noqa: E402
from perturb import FUNCTION_WORDS, METHODS, clause_signature, perturb_distinct  # noqa: E402

MIN_WORDS = 3                 # same rule as v1: shorter reviews are not perturbed
TRAIN_TARGET = 600            # v1 recipe: 300 originals x 2 perturbations ...
TRAIN_AUG_PER_EXAMPLE = 2
TRAIN_RATIO_CAP = 0.20        # ... capped at 20% of the clean train size
VAL_PER_METHOD = 1            # 4 perturbations per val review
TEST_PER_METHOD = 2           # up to 8 perturbations per test review


def _row(src, text, method, split, k):
    return {
        "review_id": f"{split}_{src['review_id']}_{k}",
        "source_review_id": src["review_id"],
        "text": text,
        "original_text": " ".join(str(src["text"]).split()),
        "aspect": src["aspect"],
        "sentiment": src["sentiment"],
        "complexity": src.get("complexity", ""),
        "method": method,
        "is_adversarial": True,
    }


def audit(adv):
    ok = adv.apply(lambda r: clause_signature(r["text"]) == clause_signature(r["original_text"]), axis=1)
    return {"checked": int(len(adv)), "label_bearing_words_preserved": int(ok.sum())}


def build_train(df, rng):
    eligible = [r for _, r in df.iterrows() if len(str(r["text"]).split()) >= MIN_WORDS]
    n_orig = min(TRAIN_TARGET // TRAIN_AUG_PER_EXAMPLE, len(eligible))
    originals = rng.sample(eligible, n_orig)
    rows = []
    for src in originals:
        made = []
        for k in range(TRAIN_AUG_PER_EXAMPLE):
            method = rng.choice(METHODS)
            t = perturb_distinct(str(src["text"]), method, rng, avoid=made)
            if t is not None:
                made.append(t)
                rows.append(_row(src, t, method, "advtr", k))
    cap = int(len(df) * TRAIN_RATIO_CAP)
    if len(rows) > cap:
        rows = rng.sample(rows, cap)
    return pd.DataFrame(rows)


def build_eval(df, rng, per_method, split, forbidden=frozenset()):
    """``forbidden``: texts the perturbation may not equal (train texts), so the
    held-out sets contain no sentence that was seen in training."""
    rows, skipped_short, missing = [], 0, 0
    for _, src in df.iterrows():
        if len(str(src["text"]).split()) < MIN_WORDS:
            skipped_short += 1
            continue
        made, k = [], 0
        for method in METHODS:
            for _ in range(per_method):
                t = perturb_distinct(str(src["text"]), method, rng, avoid=set(made) | forbidden)
                if t is None:
                    missing += 1
                    continue
                made.append(t)
                rows.append(_row(src, t, method, split, k))
                k += 1
    return pd.DataFrame(rows), {"skipped_short_reviews": skipped_short, "failed_perturbations": missing}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    p = os.path.join(args.data_dir, "processed_data")
    out = os.path.join(args.data_dir, "adversarial_v2")
    train, val, test = (read_csv(os.path.join(p, f"{s}.csv")) for s in ("train", "val", "test"))

    norm = lambda s: " ".join(str(s).split())  # noqa: E731
    adv_train = build_train(train, random.Random(args.seed + 1))
    seen = frozenset(train["text"].map(norm)) | frozenset(adv_train["text"])
    adv_val, val_info = build_eval(val, random.Random(args.seed + 2), VAL_PER_METHOD, "advval", seen)
    adv_test, test_info = build_eval(test, random.Random(args.seed + 3), TEST_PER_METHOD, "advte", seen)

    # ---------------- leakage checks (fail loudly) ----------------
    ids = {s: set(d["review_id"]) for s, d in (("train", train), ("val", val), ("test", test))}
    assert set(adv_train["source_review_id"]) <= ids["train"], "adv_train must come from train only"
    assert set(adv_val["source_review_id"]) <= ids["val"], "adv_val must come from val only"
    assert set(adv_test["source_review_id"]) <= ids["test"], "adv_test must come from test only"
    train_texts = set(train["text"].map(norm)) | set(adv_train["text"])
    leaks = {
        "adv_test_text_in_train_or_adv_train": int(adv_test["text"].isin(train_texts).sum()),
        "adv_val_text_in_train_or_adv_train": int(adv_val["text"].isin(train_texts).sum()),
        "test_text_in_train": int(test["text"].map(norm).isin(set(train["text"].map(norm))).sum()),
        "val_text_in_train": int(val["text"].map(norm).isin(set(train["text"].map(norm))).sum()),
    }
    assert leaks["adv_test_text_in_train_or_adv_train"] == 0
    assert leaks["adv_val_text_in_train_or_adv_train"] == 0
    audits = {"adv_train": audit(adv_train), "adv_val": audit(adv_val), "adv_test": audit(adv_test)}
    for name, a in audits.items():
        assert a["checked"] == a["label_bearing_words_preserved"], f"{name}: label-bearing word changed"

    write_csv(adv_train, os.path.join(out, "adv_train.csv"))
    write_csv(adv_val, os.path.join(out, "adv_val.csv"))
    write_csv(adv_test, os.path.join(out, "adv_test.csv"))
    mixed = pd.concat(
        [train.assign(is_adversarial=False, method="clean"), adv_train], ignore_index=True
    ).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    write_csv(mixed, os.path.join(out, "train_with_adversarial_v2.csv"))

    files = ["adv_train.csv", "adv_val.csv", "adv_test.csv", "train_with_adversarial_v2.csv"]
    manifest = {
        "generator": "src/build_adversarial.py",
        "seed": args.seed,
        "parameters": {
            "min_words": MIN_WORDS,
            "deletion_p": 0.10, "swap_n": "max(1, len//8)", "insertion_n": "max(1, len//10)",
            "mixed": "deletion p=0.08 then 1 swap",
            "constraints": "deletion/insertion only on the function-word allow-list; swaps within one "
                           "clause, never moving negations or clause boundaries (perturb.py)",
            "function_words": len(FUNCTION_WORDS),
            "train_originals": TRAIN_TARGET // TRAIN_AUG_PER_EXAMPLE,
            "train_aug_per_example": TRAIN_AUG_PER_EXAMPLE,
            "train_cap_ratio_of_clean_train": TRAIN_RATIO_CAP,
            "val_per_method": VAL_PER_METHOD, "test_per_method": TEST_PER_METHOD,
        },
        "counts": {
            "train": len(train), "val": len(val), "test": len(test),
            "adv_train": len(adv_train),
            "adv_train_unique_originals": int(adv_train["source_review_id"].nunique()),
            "adv_train_share_of_mixed": round(len(adv_train) / (len(train) + len(adv_train)), 4),
            "mixed_train": len(mixed),
            "adv_val": len(adv_val), "adv_val_reviews": int(adv_val["source_review_id"].nunique()),
            "adv_test": len(adv_test), "adv_test_reviews": int(adv_test["source_review_id"].nunique()),
            "adv_train_methods": adv_train["method"].value_counts().to_dict(),
            "adv_test_methods": adv_test["method"].value_counts().to_dict(),
        },
        "val_info": val_info,
        "test_info": test_info,
        "leakage_checks": leaks,
        "label_preservation_audit": audits,
        "sha256": {f: sha256_of(os.path.join(out, f)) for f in files},
    }
    save_json(manifest, os.path.join(out, "manifest.json"))
    print(pd.Series(manifest["counts"]).to_string())
    print("leakage checks:", leaks)
    print("label-preservation audit:", audits)
    print("wrote", out)


if __name__ == "__main__":
    main()
