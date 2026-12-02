"""Final (test-time) evaluation. Identical for every model.

Reported quantities
-------------------
clean            : metrics on the 605-review clean test set.
adv              : metrics on ALL perturbed test rows (adv_test.csv; up to 8
                   label-preserving perturbations, mean 7.3, of each of the 586
                   test reviews that could be perturbed).
adv_by_method    : the same, split by perturbation method.
worst_of_k       : a test review counts as correct only if ALL of its
                   perturbations are classified correctly (joint). This is the
                   adversarial (worst-case over K attempts) accuracy.
robustness       : adv joint acc / clean joint acc on the SAME 586 reviews.
                   (v1 divided by accuracy on a different set of reviews.)
"""
import numpy as np
import pandas as pd

from common import classification_metrics, make_loader
from models import predict


def _correct(ap, sp, at, st):
    return (ap == at) & (sp == st)


def evaluate_on_test(model, tokenizer, splits, device, batch_size=64, num_workers=2):
    test, adv = splits["test"], splits["adv_test"]
    lt = make_loader(test, tokenizer, batch_size, shuffle=False, num_workers=num_workers)
    la = make_loader(adv, tokenizer, batch_size, shuffle=False, num_workers=num_workers)

    ap, sp, at, st = predict(model, lt, device)
    xap, xsp, xat, xst = predict(model, la, device)

    out = {"clean": classification_metrics(at, ap, st, sp),
           "adv": classification_metrics(xat, xap, xst, xsp)}

    out["adv_by_method"] = {}
    methods = adv["method"].to_numpy()
    for m in sorted(set(methods)):
        k = methods == m
        out["adv_by_method"][m] = classification_metrics(xat[k], xap[k], xst[k], xsp[k])

    if "complexity" in test.columns:
        out["clean_by_complexity"] = {}
        cx = test["complexity"].astype(str).to_numpy()
        for c in sorted(set(cx)):
            k = cx == c
            out["clean_by_complexity"][c] = classification_metrics(at[k], ap[k], st[k], sp[k])

    clean_ok = pd.Series(_correct(ap, sp, at, st), index=test["review_id"].to_numpy())
    adv_ok = pd.DataFrame({"src": adv["source_review_id"].to_numpy(), "ok": _correct(xap, xsp, xat, xst)})
    per_review_all_ok = adv_ok.groupby("src")["ok"].all()
    covered = clean_ok.loc[per_review_all_ok.index]

    out["n_covered_reviews"] = int(len(per_review_all_ok))
    out["clean_joint_acc_covered"] = float(covered.mean())
    out["worst_of_k_joint_acc"] = float(per_review_all_ok.mean())
    out["consistency_given_clean_correct"] = float(per_review_all_ok[covered.to_numpy()].mean())
    out["robustness"] = out["adv"]["joint_acc"] / max(out["clean_joint_acc_covered"], 1e-8)

    # Per-item predictions AND gold labels, so significance tests need no re-alignment.
    out["predictions"] = {
        "clean_review_id": test["review_id"].tolist(),
        "clean_aspect": ap.tolist(), "clean_sentiment": sp.tolist(),
        "clean_aspect_true": at.tolist(), "clean_sentiment_true": st.tolist(),
        "adv_source_review_id": adv["source_review_id"].tolist(),
        "adv_aspect": xap.tolist(), "adv_sentiment": xsp.tolist(),
        "adv_aspect_true": xat.tolist(), "adv_sentiment_true": xst.tolist(),
    }
    return out


def summary_line(r):
    return (f"clean acc {r['clean']['joint_acc']:.4f} | clean F1 {r['clean']['joint_macro_f1']:.4f} | "
            f"adv acc {r['adv']['joint_acc']:.4f} | adv F1 {r['adv']['joint_macro_f1']:.4f} | "
            f"worst-of-k {r['worst_of_k_joint_acc']:.4f} | robustness {r['robustness']:.4f}")
