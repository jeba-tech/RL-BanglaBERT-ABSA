"""Build every table, statistic and figure for the paper from run result files.

    python src/aggregate.py --runs_dir runs

Writes to <runs_dir>/report/:
    tables.md          all tables (Markdown, for reading / the README)
    tables.tex         the same tables as LaTeX (booktabs)
    summary.json       every aggregated number, machine-readable
    figures/*.png|pdf  figures

Conventions (state them in the paper):
  * mean +- SAMPLE standard deviation (ddof=1) over seeds.
  * significance: paired bootstrap over test reviews (10,000 resamples,
    perturbations of one review resampled together), on the seed-averaged
    difference; plus exact McNemar tests per seed (clean, worst-of-K).
"""
import argparse
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_json, save_json  # noqa: E402

NAMES = {
    "rl": "RL-BanglaBERT (proposed)",
    "baseline": "BanglaBERT",
    "mbert": "mBERT",
    "aug_ce": "Aug-CE control (no RL)",
    "continue_clean": "Clean-continuation control",
    "rl_no_kl": "RL w/o KL",
    "rl_ppo_only": "RL, PPO only (no CE)",
    "baseline_noln": "BanglaBERT w/o LayerNorm",
    "rl_noln": "RL w/o LayerNorm",
    # second backbone: Bangla-BERT (Sarker, 2020)
    "sagor_baseline": "Bangla-BERT (Sarker)",
    "sagor_rl": "RL on Bangla-BERT (Sarker)",
    "sagor_aug_ce": "Aug-CE on Bangla-BERT (Sarker)",
    "sagor_continue_clean": "Clean-continuation on Bangla-BERT (Sarker)",
    "sagor_rl_no_kl": "RL w/o KL on Bangla-BERT (Sarker)",
    "sagor_rl_ppo_only": "RL, PPO only, on Bangla-BERT (Sarker)",
    "sagor_baseline_noln": "Bangla-BERT (Sarker) w/o LayerNorm",
    "sagor_rl_noln": "RL w/o LayerNorm on Bangla-BERT (Sarker)",
}
MAIN = ["baseline", "mbert", "continue_clean", "aug_ce", "rl"]
SECOND = ["sagor_baseline", "sagor_continue_clean", "sagor_aug_ce", "sagor_rl"]
ABLATION = ["rl", "rl_no_kl", "rl_ppo_only", "rl_noln", "baseline_noln", "aug_ce", "continue_clean"]
PAIRS = [("rl", "baseline"), ("rl", "aug_ce"), ("rl", "mbert"), ("rl", "continue_clean"),
         ("aug_ce", "baseline"),
         ("sagor_rl", "sagor_baseline"), ("sagor_rl", "sagor_aug_ce"),
         ("baseline", "sagor_baseline")]
# Fixed colour per model (validated categorical slots 1-5, light surface).
COLORS = {"rl": "#257de0", "baseline": "#f47230", "mbert": "#00b894", "aug_ce": "#f2a600",
          "continue_clean": "#ee7fac"}
METRICS = [
    ("clean_acc", "Clean acc", lambda r: r["test"]["clean"]["joint_acc"]),
    ("clean_f1", "Clean F1", lambda r: r["test"]["clean"]["joint_macro_f1"]),
    ("adv_acc", "Pert. acc", lambda r: r["test"]["adv"]["joint_acc"]),
    ("adv_f1", "Pert. F1", lambda r: r["test"]["adv"]["joint_macro_f1"]),
    ("worst", "Worst-of-K", lambda r: r["test"]["worst_of_k_joint_acc"]),
    ("rob", "Robustness", lambda r: r["test"]["robustness"]),
]
N_BOOT = 10_000


# ---------------------------------------------------------------------------
def load_all(results_dir):
    res = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        r = load_json(p)
        res[r["experiment"]][r["seed"]] = r
    return res


def msd(values):
    v = np.asarray(values, dtype=float)
    sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    return float(v.mean()), sd, len(v)


def fmt(m, sd, digits=4):
    return f"{m:.{digits}f} ± {sd:.{digits}f}" if not math.isnan(sd) else f"{m:.{digits}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def tex_table(header, rows, caption, label):
    esc = lambda s: str(s).replace("±", r"$\pm$").replace("_", r"\_").replace("%", r"\%")  # noqa: E731
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\small", r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}", r"\toprule",
             " & ".join(esc(h) for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(c) for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-item correctness, used for the significance tests
# ---------------------------------------------------------------------------
def correctness(r):
    """Per-item correctness for one run, from the predictions + gold labels it stored."""
    p = {k: np.asarray(v) for k, v in r["test"]["predictions"].items()}
    clean = (p["clean_aspect"] == p["clean_aspect_true"]) & (p["clean_sentiment"] == p["clean_sentiment_true"])
    adv = (p["adv_aspect"] == p["adv_aspect_true"]) & (p["adv_sentiment"] == p["adv_sentiment_true"])
    order = np.argsort(p["clean_review_id"], kind="stable")
    groups, codes = np.unique(p["adv_source_review_id"], return_inverse=True)
    sums = np.bincount(codes, weights=adv.astype(float), minlength=len(groups))
    counts = np.bincount(codes, minlength=len(groups)).astype(float)
    return {"clean": clean[order].astype(float), "clean_ids": p["clean_review_id"][order],
            "adv_sum": sums, "adv_cnt": counts, "groups": groups, "worst": (sums == counts).astype(float)}


def mcnemar_p(a_ok, b_ok):
    b = int(np.sum((a_ok == 1) & (b_ok == 0)))
    c = int(np.sum((a_ok == 0) & (b_ok == 1)))
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p), b, c


def paired_tests(res, a, b, rng):
    seeds = sorted(set(res.get(a, {})) & set(res.get(b, {})))
    if not seeds:
        return None
    A = [correctness(res[a][s]) for s in seeds]
    B = [correctness(res[b][s]) for s in seeds]
    for x in A + B:  # every run must be scored on the identical items
        assert np.array_equal(x["clean_ids"], A[0]["clean_ids"]) and np.array_equal(x["groups"], A[0]["groups"])
    n_clean, n_grp = len(A[0]["clean"]), len(A[0]["worst"])
    idx_c = rng.integers(0, n_clean, size=(N_BOOT, n_clean))
    idx_g = rng.integers(0, n_grp, size=(N_BOOT, n_grp))

    def boot(stat):
        point = np.mean([stat(x, None) - stat(y, None) for x, y in zip(A, B)])
        reps = np.mean([stat(x, True) - stat(y, True) for x, y in zip(A, B)], axis=0)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        p = 2 * min(np.mean(reps <= 0), np.mean(reps >= 0))
        return {"diff": float(point), "ci95": [float(lo), float(hi)], "p_boot": float(min(1.0, p))}

    out = {
        "seeds": seeds,
        "clean_acc": boot(lambda d, bs: d["clean"][idx_c].mean(1) if bs else d["clean"].mean()),
        "adv_acc": boot(lambda d, bs: (d["adv_sum"][idx_g].sum(1) / d["adv_cnt"][idx_g].sum(1)) if bs
                        else d["adv_sum"].sum() / d["adv_cnt"].sum()),
        "worst_of_k": boot(lambda d, bs: d["worst"][idx_g].mean(1) if bs else d["worst"].mean()),
        "mcnemar_clean": [mcnemar_p(x["clean"], y["clean"]) for x, y in zip(A, B)],
        "mcnemar_worst": [mcnemar_p(x["worst"], y["worst"]) for x, y in zip(A, B)],
    }
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9c9c")
    ax.tick_params(colors="#444444", labelsize=9)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def role(e):
    return e[len("sagor_"):] if e.startswith("sagor_") else e


def fig_main(res, path, models=("rl", "baseline", "mbert", "aug_ce", "continue_clean"), title=None):
    import matplotlib.pyplot as plt
    models = [m for m in models if m in res]
    if not models:
        return
    panels = [("clean_acc", "Clean test"), ("adv_acc", "Perturbed test (random)"), ("worst", "Perturbed test (worst-of-K)")]
    get = {k: f for k, _, f in METRICS}
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.55 * len(models) + 1.6), sharey=True)
    for ax, (key, panel_title) in zip(axes, panels):
        for i, m in enumerate(models):
            mean, sd, _ = msd([get[key](r) for r in res[m].values()])
            y = len(models) - 1 - i
            ax.errorbar(mean, y, xerr=0 if math.isnan(sd) else sd, fmt="o", ms=8, color=COLORS[role(m)],
                        ecolor="#666666", elinewidth=1.2, capsize=3, mec="white", mew=2, zorder=3)
            ax.annotate(f"{mean:.3f}", (mean, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color="#191919")
        ax.set_title(panel_title, fontsize=10.5, color="#191919")
        ax.set_xlabel("Joint accuracy", fontsize=9, color="#444444")
        _style(ax)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([NAMES[m] for m in reversed(models)], fontsize=9.5)
    axes[0].set_ylim(-0.6, len(models) - 0.4)
    fig.suptitle(title or "Test accuracy (mean ± sample SD over seeds)", fontsize=11.5, color="#191919")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_by_method(res, path):
    import matplotlib.pyplot as plt
    models = [m for m in ["rl", "baseline", "mbert", "aug_ce"] if m in res]
    methods = sorted(next(iter(next(iter(res.values())).values()))["test"]["adv_by_method"])
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(7.5, 1.0 * len(methods) + 1.2))
    # first model in the legend is drawn on top of each group
    off = np.linspace(0.27, -0.27, len(models)) if len(models) > 1 else [0.0]
    for j, m in enumerate(models):
        for i, meth in enumerate(methods):
            mean, sd, _ = msd([r["test"]["adv_by_method"][meth]["joint_acc"] for r in res[m].values()])
            sd = 0.0 if math.isnan(sd) else sd
            y = len(methods) - 1 - i + off[j]
            ax.errorbar(mean, y, xerr=sd, fmt="o", ms=7, color=COLORS[m], ecolor="#666666", elinewidth=1.1,
                        capsize=2.5, mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{mean:.3f}", (mean + sd, y), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color="#444444")
    handles = [Line2D([], [], marker="o", ls="", ms=7, color=COLORS[m], mec="white", mew=1.5, label=NAMES[m])
               for m in models]
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([m.capitalize() for m in reversed(methods)], fontsize=9.5)
    ax.set_xlabel("Joint accuracy on perturbed test set", fontsize=9, color="#444444")
    ax.set_title("Accuracy by perturbation method (mean ± SD over seeds)", fontsize=11, color="#191919")
    _style(ax)
    ax.legend(handles=handles, fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.margins(x=0.08)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_convergence(res, exp, path):
    import matplotlib.pyplot as plt
    seeds = sorted(res.get(exp, {}))
    if not seeds:
        return
    fig, axes = plt.subplots(1, len(seeds), figsize=(4.2 * len(seeds), 3.6), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], seeds):
        r = res[exp][s]
        h = pd.DataFrame(r["history"])
        ax.plot(h["epoch"], h["val_clean_joint_acc"], "-o", ms=4, lw=2, color="#257de0", label="Val clean acc")
        ax.plot(h["epoch"], h["val_adv_joint_acc"], "-s", ms=4, lw=2, color="#f47230", label="Val perturbed acc")
        ax.axhline(r["clean_acc_floor"], color="#666666", lw=1.2, ls="--", label=f"Clean floor ({r['clean_acc_floor']:.4f})")
        ax.axvline(r["best_epoch"], color="#191919", lw=1, ls=":", label=f"Selected epoch ({r['best_epoch']})")
        ax.set_title(f"Seed {s}", fontsize=10.5, color="#191919")
        ax.set_xlabel("Epoch (0 = initial baseline weights)", fontsize=8.5, color="#444444")
        _style(ax)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    axes[0][0].set_ylabel("Joint accuracy (validation)", fontsize=9, color="#444444")
    fig.suptitle(f"{NAMES[exp]}: training convergence (logged values)", fontsize=11.5, color="#191919")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    args = ap.parse_args()

    res = load_all(os.path.join(args.runs_dir, "results"))
    if not res:
        raise SystemExit("no result files found")
    out_dir = os.path.join(args.runs_dir, "report")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    rng = np.random.default_rng(12345)
    md, tex, summary = [], [], {"experiments": {}, "significance": {}}

    if any(r["smoke"] for e in res.values() for r in e.values()):
        md.append("> **SMOKE-TEST RESULTS (tiny random model) — not real numbers.**\n")

    # ---- Table A: main results ------------------------------------------
    header = ["Model", "Seeds"] + [lab for _, lab, _ in METRICS]
    rows = []
    def main_rows(exps):
        out = []
        for e in exps:
            if e not in res:
                continue
            cells, agg = [NAMES.get(e, e), str(len(res[e]))], {}
            for key, _, f in METRICS:
                m, sd, n = msd([f(r) for r in res[e].values()])
                cells.append(fmt(m, sd))
                agg[key] = {"mean": m, "sd": sd, "n": n}
            out.append(cells)
            summary["experiments"][e] = agg
        return out

    rest = [e for e in res if e not in MAIN + ABLATION + SECOND and not e.startswith("sagor_")]
    rows = main_rows(MAIN + rest)
    for e in res:  # every experiment goes into summary.json, also those not in this table
        if e not in summary["experiments"]:
            main_rows([e])
    md += ["## Table A. Main results (test set)", md_table(header, rows),
           "Acc = joint (aspect and sentiment both correct). F1 = macro-F1 over joint classes. "
           "Pert. = label-preserving word-level perturbations of the held-out test reviews "
           "(up to 8 per review, mean 7.3). "
           "Worst-of-K = review counted correct only if all of its perturbations are correct. "
           "Robustness = Pert. acc / clean acc on the same reviews. Mean ± sample SD over seeds.", ""]
    tex.append(tex_table(header, rows, "Main results on the held-out test set (mean $\\pm$ sample SD over seeds).", "tab:main"))

    # ---- Table A2: second backbone ------------------------------------------
    rows2 = main_rows([e for e in SECOND if e in res])
    if rows2:
        md += ["## Table A2. Second backbone: Bangla-BERT (Sarker, 2020)", md_table(header, rows2),
               "Same data, recipe and metrics as Table A; only the encoder differs.", ""]
        tex.append(tex_table(header, rows2, "Results with a second Bangla encoder, Bangla-BERT (Sarker, 2020) "
                             "(mean $\\pm$ sample SD over seeds).", "tab:second"))

    # ---- Table B: per seed ---------------------------------------------------
    header_b = ["Model", "Seed", "Best epoch"] + [lab for _, lab, _ in METRICS]
    rows_b = []
    for e in [x for x in MAIN + ABLATION + SECOND if x in res] + [x for x in res if x not in MAIN + ABLATION + SECOND]:
        if any(r[0] == NAMES.get(e, e) for r in rows_b):
            continue
        for s in sorted(res[e]):
            r = res[e][s]
            rows_b.append([NAMES.get(e, e), s, r["best_epoch"]] + [f"{f(r):.4f}" for _, _, f in METRICS])
    md += ["## Table B. Per-seed results", md_table(header_b, rows_b), ""]
    tex.append(tex_table(header_b, rows_b, "Per-seed test results.", "tab:perseed"))

    # ---- Table C: ablations / controls ---------------------------------------
    abl = [e for e in ABLATION if e in res]
    if len(abl) > 1:
        header_c = ["Variant", "Seeds", "Clean acc", "Pert. acc", "Worst-of-K", "Robustness"]
        get = {k: f for k, _, f in METRICS}
        rows_c = [[NAMES[e], len(res[e])] + [fmt(*msd([get[k](r) for r in res[e].values()])[:2])
                                             for k in ("clean_acc", "adv_acc", "worst", "rob")] for e in abl]
        md += ["## Table C. Ablations and controls", md_table(header_c, rows_c), ""]
        tex.append(tex_table(header_c, rows_c, "Ablations of RL-BanglaBERT and training controls.", "tab:ablation"))

    # ---- Table D: by perturbation method -------------------------------------
    any_r = next(iter(next(iter(res.values())).values()))
    methods = sorted(any_r["test"]["adv_by_method"])
    header_d = ["Model"] + [m.capitalize() for m in methods]
    rows_d = [[NAMES.get(e, e)] + [fmt(*msd([r["test"]["adv_by_method"][m]["joint_acc"] for r in res[e].values()])[:2])
                                   for m in methods] for e in MAIN + SECOND if e in res]
    md += ["## Table D. Perturbed-test joint accuracy by method", md_table(header_d, rows_d), ""]
    tex.append(tex_table(header_d, rows_d, "Joint accuracy on the perturbed test set, by perturbation method.", "tab:method"))

    # ---- Table E: significance -----------------------------------------------
    header_e = ["Comparison", "Metric", "Diff (pp)", "95% CI (pp)", "p (bootstrap)", "McNemar p per seed"]
    rows_e = []
    for a, b in PAIRS:
        t = paired_tests(res, a, b, rng)
        if t is None:
            continue
        summary["significance"][f"{a}_vs_{b}"] = t
        for key, lab, mc in (("clean_acc", "Clean acc", "mcnemar_clean"), ("adv_acc", "Pert. acc", None),
                             ("worst_of_k", "Worst-of-K", "mcnemar_worst")):
            d = t[key]
            mcn = ", ".join(f"{p:.3g}" for p, _, _ in t[mc]) if mc else "—"
            rows_e.append([f"{NAMES[a]} vs {NAMES[b]}", lab, f"{100 * d['diff']:+.2f}",
                           f"[{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}]",
                           (f"{d['p_boot']:.4f}" if d["p_boot"] > 0 else f"< {1 / N_BOOT:g}"), mcn])
    if rows_e:
        md += ["## Table E. Paired significance tests", md_table(header_e, rows_e),
               f"Paired bootstrap over test reviews ({N_BOOT:,} resamples; the perturbations of a review are "
               "resampled together), on the difference averaged over seeds. McNemar: exact two-sided test per seed. "
               "No test is done on the 'Pert. acc' rows per seed because perturbations of one review are not independent.", ""]
        tex.append(tex_table(header_e, rows_e, "Paired significance tests.", "tab:significance"))

    # ---- Table F: training details -----------------------------------------
    header_f = ["Model", "Seed", "Best epoch", "Epochs run", "Clean floor", "Mean epoch time (s)", "Parameters"]
    rows_f = []
    for e in [x for x in MAIN + ABLATION + SECOND if x in res]:
        if any(r[0] == NAMES[e] for r in rows_f):
            continue
        for s in sorted(res[e]):
            r = res[e][s]
            h = pd.DataFrame(r["history"])
            t = h["epoch_train_seconds"].dropna().mean() if "epoch_train_seconds" in h else float("nan")
            fl = f"{r['clean_acc_floor']:.4f}" if r["clean_acc_floor"] is not None else "—"
            rows_f.append([NAMES[e], s, r["best_epoch"], int(h["epoch"].max()), fl, f"{t:.0f}", f"{r['num_parameters']:,}"])
    md += ["## Table F. Training details (from logs)", md_table(header_f, rows_f), ""]
    tex.append(tex_table(header_f, rows_f, "Training details taken from the run logs.", "tab:training"))

    # ---- Table G/H: convergence (replace the paper's Tables 8 and 9) ---------
    for e, title in (("rl", "G. RL-BanglaBERT convergence"), ("baseline", "H. Baseline convergence")):
        if e in res and 42 in res[e]:
            h = pd.DataFrame(res[e][42]["history"])
            keep = [c for c in ["epoch", "train_loss", "train_joint_acc", "val_joint_acc", "ce_loss", "ppo_loss",
                                "kl", "ppo_kl", "ppo_clip_frac", "ppo_reward_mean", "val_clean_joint_acc",
                                "val_adv_joint_acc", "selection_score", "meets_floor", "saved"] if c in h]
            rows_g = [[(f"{v:.4f}" if isinstance(v, float) else v) for v in row] for row in h[keep].itertuples(index=False)]
            md += [f"## Table {title} (seed 42, every epoch, logged)", md_table(keep, rows_g), ""]
            tex.append(tex_table(keep, rows_g, f"{title.split('. ', 1)[1]} (seed 42, logged values).", f"tab:conv_{e}"))

    # ---- compute cost ---------------------------------------------------------
    def epoch_time(e):
        ts = [pd.DataFrame(r["history"])["epoch_train_seconds"].dropna().mean() for r in res.get(e, {}).values()]
        return float(np.mean(ts)) if ts else float("nan")
    if "rl" in res and "baseline" in res:
        # per epoch over the same 2,819 clean reviews; the baseline uses batch 16, RL batch 32
        summary["epoch_time_seconds"] = {e: epoch_time(e) for e in res}
        md += [f"Mean training time per epoch: RL-BanglaBERT {epoch_time('rl'):.0f}s vs baseline "
               f"{epoch_time('baseline'):.0f}s (ratio {epoch_time('rl') / epoch_time('baseline'):.2f}).", ""]

    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(out_dir, "tables.tex"), "w", encoding="utf-8") as f:
        f.write("% Generated by src/aggregate.py - do not edit by hand.\n% Needs \\usepackage{booktabs}\n\n")
        f.write("\n\n".join(tex))
    save_json(summary, os.path.join(out_dir, "summary.json"))

    fig_main(res, os.path.join(fig_dir, "fig_main_results"))
    fig_main(res, os.path.join(fig_dir, "fig_second_backbone"), models=("sagor_rl", "sagor_baseline", "sagor_aug_ce"),
             title="Second backbone, Bangla-BERT (Sarker): test accuracy (mean ± sample SD over seeds)")
    fig_by_method(res, os.path.join(fig_dir, "fig_by_method"))
    fig_convergence(res, "rl", os.path.join(fig_dir, "fig_rl_convergence"))
    print("\n".join(md))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
