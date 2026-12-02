"""Generate the dataset tables of the paper directly from the CSV files.

    python src/dataset_stats.py --data_dir data

Writes data/dataset_statistics.md and data/dataset_statistics.tex.
(The first version of the paper reported a near-perfectly balanced class
distribution that does not match the released data; use these tables instead.)
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ASPECTS, SENTIMENTS, load_splits, read_csv  # noqa: E402

PRETTY = {"ambiance": "Ambiance", "cleanliness": "Cleanliness", "food_quality": "Food quality",
          "price": "Price", "service": "Service", "negative": "Negative", "neutral": "Neutral",
          "positive": "Positive"}


def counts(splits, col, values, names):
    rows = []
    for v in values:
        row = [PRETTY.get(v, v)]
        for n in names:
            c = int((splits[n][col] == v).sum())
            row.append(f"{c:,} ({100 * c / len(splits[n]):.1f}%)")
        row.append(f"{sum(int((splits[n][col] == v).sum()) for n in ('train', 'val', 'test')):,}")
        rows.append(row)
    return rows


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def tex(header, rows, caption, label):
    e = lambda s: str(s).replace("%", r"\%").replace("_", r"\_")  # noqa: E731
    # numeric columns right-aligned, text columns (e.g. "Used for") left-aligned
    numeric = lambda s: str(s).replace(",", "").replace(".", "").replace("%", "").replace("(", "").replace(")", "").replace(" ", "").isdigit()  # noqa: E731
    align = "l" + "".join("r" if all(numeric(r[i]) for r in rows) else "l" for i in range(1, len(header)))
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      r"\small", r"\begin{tabular}{" + align + "}", r"\toprule",
                      " & ".join(map(e, header)) + r" \\", r"\midrule"]
                     + [" & ".join(map(e, r)) + r" \\" for r in rows]
                     + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()
    s = load_splits(args.data_dir)
    raw = read_csv(os.path.join(args.data_dir, "ABSA_Cleaned_Original_Raw_Data.csv"))
    names = ["train", "val", "test", "adv_train", "adv_val", "adv_test"]
    head_names = ["Train", "Val", "Test", "Pert. train", "Pert. val", "Pert. test"]

    t1_header = ["Split", "Instances", "Source reviews", "Used for"]
    t1 = [
        ["Train (clean)", f"{len(s['train']):,}", f"{len(s['train']):,}", "training (all models)"],
        ["Validation (clean)", f"{len(s['val']):,}", f"{len(s['val']):,}", "model selection"],
        ["Test (clean)", f"{len(s['test']):,}", f"{len(s['test']):,}", "final evaluation only"],
        ["Perturbed train", f"{len(s['adv_train']):,}", f"{s['adv_train']['source_review_id'].nunique():,} train reviews",
         "training (RL-BanglaBERT, Aug-CE)"],
        ["Perturbed validation", f"{len(s['adv_val']):,}", f"{s['adv_val']['source_review_id'].nunique():,} val reviews",
         "model selection (RL-BanglaBERT, Aug-CE)"],
        ["Perturbed test", f"{len(s['adv_test']):,}", f"{s['adv_test']['source_review_id'].nunique():,} test reviews",
         "final evaluation only"],
        ["Mixed training set", f"{len(s['train']) + len(s['adv_train']):,}", "—",
         f"clean train + perturbed train ({100 * len(s['adv_train']) / (len(s['train']) + len(s['adv_train'])):.1f}% perturbed)"],
    ]
    asp_header = ["Aspect"] + head_names + ["Total (clean)"]
    sen_header = ["Sentiment"] + head_names + ["Total (clean)"]
    t2a = counts(s, "aspect", ASPECTS, names)
    t2b = counts(s, "sentiment", SENTIMENTS, names)
    cx_vals = sorted(set(s["train"]["complexity"].astype(str)))
    cx_header = ["Complexity", "Train", "Val", "Test", "Total"]
    t3 = [[c] + [f"{int((s[n]['complexity'].astype(str) == c).sum()):,}" for n in ("train", "val", "test")]
          + [f"{sum(int((s[n]['complexity'].astype(str) == c).sum()) for n in ('train', 'val', 'test')):,}"]
          for c in cx_vals]
    meth = pd.crosstab(pd.concat([s[n]["method"] for n in ("adv_train", "adv_val", "adv_test")]),
                       pd.concat([pd.Series([h] * len(s[n])) for n, h in
                                  (("adv_train", "Pert. train"), ("adv_val", "Pert. val"), ("adv_test", "Pert. test"))]
                                 ).to_numpy())
    t4_header = ["Method"] + list(meth.columns)
    t4 = [[m.capitalize()] + [f"{int(v):,}" for v in meth.loc[m]] for m in meth.index]

    train_texts = set(s["train"]["text"])
    overlap = {n: int(s[n]["text"].isin(train_texts).sum()) for n in ("val", "test")}
    version = ""
    vpath = os.path.join(args.data_dir, "dataset_version.json")
    if os.path.exists(vpath):
        import json
        with open(vpath, encoding="utf-8") as fh:
            v = json.load(fh)
        version = (f"Dataset version {v['dataset_version']} (src/fix_dataset.py): Unicode NFC, "
                   f"{v['labels_changed']} label corrections, spelling fixes, "
                   f"{len(v['removed_duplicates'])} duplicate validation reviews removed "
                   f"({v['reviews_v1']:,} -> {v['reviews_v2']:,} reviews). ")
    notes = (version +
             f"Raw corpus: {len(raw):,} reviews ({raw['text'].nunique():,} unique texts). "
             f"Clean splits: {len(s['train']):,} / {len(s['val']):,} / {len(s['test']):,}. "
             f"Validation / test reviews whose text also occurs in training: "
             f"{overlap['val']} / {overlap['test']}. "
             "Note: the class distribution is imbalanced (it is NOT balanced as stated in the first "
             "version of the paper), so macro-F1 is reported alongside accuracy. The complexity "
             "label has four values in the released data (including 'mixed'), not three.")
    out_md = "\n\n".join([
        "# Dataset statistics (generated by src/dataset_stats.py)", notes,
        "## Table 1. Splits", md(t1_header, t1),
        "## Table 2a. Aspect distribution", md(asp_header, t2a),
        "## Table 2b. Sentiment distribution", md(sen_header, t2b),
        "## Table 2c. Complexity distribution", md(cx_header, t3),
        "## Table 2d. Perturbation methods", md(t4_header, t4)])
    out_tex = "\n\n".join([
        "% Generated by src/dataset_stats.py - do not edit by hand. Needs \\usepackage{booktabs}",
        tex(t1_header, t1, "Dataset splits.", "tab:splits"),
        tex(asp_header, t2a, "Aspect category distribution (count and share of the split).", "tab:aspects"),
        tex(sen_header, t2b, "Sentiment distribution (count and share of the split).", "tab:sentiments"),
        tex(cx_header, t3, "Complexity distribution.", "tab:complexity"),
        tex(t4_header, t4, "Perturbed instances by method.", "tab:methods")])
    with open(os.path.join(args.data_dir, "dataset_statistics.md"), "w", encoding="utf-8") as f:
        f.write(out_md + "\n")
    with open(os.path.join(args.data_dir, "dataset_statistics.tex"), "w", encoding="utf-8") as f:
        f.write(out_tex + "\n")
    print(out_md)


if __name__ == "__main__":
    main()
