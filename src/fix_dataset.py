"""Dataset version 2: documented corrections to the author-written ABSA data.

Steps, applied to the raw file and to the three processed splits (the split
assignment of every review is unchanged):

  1. Unicode NFC and whitespace normalisation of every text. In version 1 the
     letters য়, ড়, ঢ় were stored precomposed in some reviews and decomposed in
     others (44 words occurred in both forms). NFC stores them decomposed,
     which is also the form in the BanglaBERT vocabulary.
  2. Spelling fixes (SPELLING below).
  3. The 19 label corrections approved by the author
     (data/label_corrections_v2.csv). Old labels are checked before changing.
  4. Removal of validation/test reviews that are exact duplicates of a
     training review after steps 1-2 (two validation reviews; no test review).

The untouched version-1 files are copied once to data/v1_original/ and are the
input of this script, so it can be re-run at any time and always gives the
same result. Every change is listed in data/dataset_changes_v2.csv.

Usage (from the repository root):
    python src/fix_dataset.py --data_dir data
then rebuild the perturbed sets:
    python src/build_adversarial.py --data_dir data
"""
import argparse
import os
import shutil
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_json, read_csv, save_json, sha256_of, write_csv  # noqa: E402

RAW = "ABSA_Cleaned_Original_Raw_Data.csv"
SPLITS = ("train", "val", "test")

# sha256 of the version-1 files as published (Zenodo v1 / first SSRN version).
V1_SHA256 = {
    RAW: "aebd22c95f59e02e371352d107da6af9688354899021966dc2ea0df50a640e5c",
    "train.csv": "912e3dbe4c8b2a2b55fcb461a978678e5acda91221caccdb88b26e325b31147d",
    "val.csv": "0f023d7fa8936708316764e32c96e66315f55743bfd971fcbd0e5fe787bb6828",
    "test.csv": "08257519cc91fd224046270cc7673b71662d96df0e139a9d4f2358db66d8b876",
}

# (review_id or None for every review, old substring, new substring, reason)
SPELLING = [
    (None, "চমৎপ্রদ", "চমকপ্রদ", "misspelling of চমকপ্রদ (amazing)"),
    (140, "পরিচ্ছন্নতা, তে অন্য", "পরিচ্ছন্নতা, তবে অন্য", "typo: তে -> তবে (but)"),
    (2147, "আছে বল হয়", "আছে বলে মনে হয়", "typo: বল হয় -> বলে মনে হয় (it seems)"),
]


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def clean_text(text: str, review_id: int, log: list, split: str) -> str:
    old = str(text)
    new = " ".join(nfc(old).split())
    if new != old:
        kind = "unicode NFC" if nfc(old) != old else "whitespace"
        log.append((review_id, split, "text", old, new, kind))
    for rid, a, b, reason in SPELLING:
        a, b = nfc(a), nfc(b)
        if (rid is None or rid == review_id) and a in new:
            fixed = new.replace(a, b)
            log.append((review_id, split, "text", new, fixed, "spelling: " + reason))
            new = fixed
    return new


def backup_v1(data_dir: str) -> str:
    """Copy the version-1 files to data/v1_original/ once, after checking that
    they really are the published version-1 files."""
    bdir = os.path.join(data_dir, "v1_original")
    if os.path.isdir(bdir):
        return bdir
    src = {RAW: os.path.join(data_dir, RAW)}
    src.update({f"{s}.csv": os.path.join(data_dir, "processed_data", f"{s}.csv") for s in SPLITS})
    for name, path in src.items():
        if sha256_of(path) != V1_SHA256[name]:
            raise SystemExit(f"{path} is not the version-1 file and data/v1_original/ is missing; "
                             "restore the version-1 data before running this script.")
    os.makedirs(bdir)
    for name, path in src.items():
        shutil.copy2(path, os.path.join(bdir, name))
    return bdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()
    d = args.data_dir
    bdir = backup_v1(d)
    for name, sha in V1_SHA256.items():
        assert sha256_of(os.path.join(bdir, name)) == sha, f"{bdir}/{name} was modified"

    maps = load_json(os.path.join(d, "processed_data", "label_mappings.json"))
    raw = read_csv(os.path.join(bdir, RAW))
    splits = {s: read_csv(os.path.join(bdir, f"{s}.csv")) for s in SPLITS}
    split_of = {rid: s for s, df in splits.items() for rid in df["review_id"]}
    assert set(split_of) == set(raw["review_id"]) and len(split_of) == len(raw)
    log = []

    # 1-2. text: NFC, whitespace, spelling (raw is the source of truth; the split
    # files hold identical texts in version 1, checked here)
    raw_text = raw.set_index("review_id")["text"]
    for s, df in splits.items():
        assert (df["text"].values == raw_text.loc[df["review_id"]].values).all(), f"{s}: text differs from raw"
    fixed_text = {rid: clean_text(t, rid, log, split_of[rid]) for rid, t in raw_text.items()}

    # 3. labels
    corr = read_csv(os.path.join(d, "label_corrections_v2.csv"))
    labels = raw.set_index("review_id")[["aspect", "sentiment"]].copy()
    for _, c in corr.iterrows():
        rid = int(c["review_id"])
        old = tuple(labels.loc[rid])
        assert old == (c["old_aspect"], c["old_sentiment"]), f"review {rid}: label is {old}, expected old label"
        assert c["new_aspect"] in maps["aspect_labels"] and c["new_sentiment"] in maps["sentiment_labels"]
        for field in ("aspect", "sentiment"):
            if labels.at[rid, field] != c[f"new_{field}"]:
                log.append((rid, split_of[rid], field, labels.at[rid, field], c[f"new_{field}"],
                            "label correction: " + str(c["reason"])))
                labels.at[rid, field] = c[f"new_{field}"]

    # 4. exact duplicates of training reviews in val/test
    train_text = {fixed_text[r]: r for r in splits["train"]["review_id"]}
    removed = set()
    for s in ("val", "test"):
        for rid in splits[s]["review_id"]:
            twin = train_text.get(fixed_text[rid])
            if twin is not None:
                removed.add(rid)
                log.append((rid, s, "removed", fixed_text[rid], "",
                            f"duplicate removed: same text as training review {twin} after normalisation"))
    assert not any(split_of[r] == "test" for r in removed), "a test review duplicates a training review"

    # write
    def apply(df, with_ids):
        df = df[~df["review_id"].isin(removed)].copy()
        df["text"] = df["review_id"].map(fixed_text)
        df["aspect"] = df["review_id"].map(labels["aspect"])
        df["sentiment"] = df["review_id"].map(labels["sentiment"])
        if with_ids:
            df["aspect_id"] = df["aspect"].map(maps["aspect_labels"])
            df["sentiment_id"] = df["sentiment"].map(maps["sentiment_labels"])
        return df

    new_raw = apply(raw, with_ids=False)
    new_splits = {s: apply(df, with_ids=True) for s, df in splits.items()}

    # checks
    assert not new_raw["text"].duplicated().any(), "duplicate texts remain"
    tr = set(new_splits["train"]["text"])
    for s in ("val", "test"):
        assert not new_splits[s]["text"].isin(tr).any(), f"{s} text in train"
    assert not new_splits["test"]["text"].isin(set(new_splits["val"]["text"])).any()
    for df in [new_raw, *new_splits.values()]:
        assert df["text"].map(lambda t: t == nfc(t)).all()

    write_csv(new_raw, os.path.join(d, RAW))
    for s, df in new_splits.items():
        write_csv(df, os.path.join(d, "processed_data", f"{s}.csv"))
    changes = pd.DataFrame(log, columns=["review_id", "split", "field", "old", "new", "reason"])
    write_csv(changes, os.path.join(d, "dataset_changes_v2.csv"))

    kinds = changes["reason"].str.split(":").str[0].value_counts().to_dict()
    summary = {
        "dataset_version": 2,
        "generator": "src/fix_dataset.py",
        "reviews_v1": len(raw), "reviews_v2": len(new_raw),
        "split_sizes_v2": {s: len(df) for s, df in new_splits.items()},
        "removed_duplicates": sorted(int(r) for r in removed),
        "texts_changed": int(changes.loc[changes["field"] == "text", "review_id"].nunique()),
        "labels_changed": int(changes.loc[changes["field"].isin(["aspect", "sentiment"]), "review_id"].nunique()),
        "aspect_changes": int((changes["field"] == "aspect").sum()),
        "sentiment_changes": int((changes["field"] == "sentiment").sum()),
        "changes_by_kind": kinds,
        "sha256": {
            RAW: sha256_of(os.path.join(d, RAW)),
            **{f"{s}.csv": sha256_of(os.path.join(d, "processed_data", f"{s}.csv")) for s in SPLITS},
            "dataset_changes_v2.csv": sha256_of(os.path.join(d, "dataset_changes_v2.csv")),
        },
    }
    save_json(summary, os.path.join(d, "dataset_version.json"))
    for k, v in summary.items():
        if k != "sha256":
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
