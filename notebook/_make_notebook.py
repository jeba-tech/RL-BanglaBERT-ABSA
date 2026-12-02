"""Writes notebook/rl_banglabert_v2_kaggle.ipynb (the Kaggle runner). Run: python notebook/_make_notebook.py"""
import json
import os
import sys

MD = r"""# RL-BanglaBERT v2: Kaggle runner (one seed per notebook)

This notebook only **runs** the experiments. All logic is in `src/`, so the code in the
paper's repository is exactly the code that produced the numbers.

### Settings (right-hand panel → *Session options*)
* **Accelerator: GPU T4 x2.** Two runs are executed at the same time, one per GPU.
  (Do not choose P100: recent PyTorch builds no longer support it.)
* **Internet: On.** Models come from HuggingFace, and the csebuetnlp normalizer from GitHub.
* **Input:** attach the Dataset that contains this repository (any folder layout works).

### Run
Set `SEEDS` in the config cell (this notebook = one seed), then **Save Version → Save & Run All
(Commit)**. The run continues in the background and stops by itself, so no quota is wasted.

`PLAN = "full"`: main backbone BanglaBERT (csebuetnlp) with all controls and ablations,
mBERT, and the core runs on the second backbone Bangla-BERT (Sarker). Runs are executed in
priority order, so if a session is interrupted the most important results exist.

### Output
`/kaggle/working/rl_banglabert_v2_runs_seed-<seed>.zip` (results, logs, report; no weights).
"""

CELLS = [
    ("code", """# ---------------- config ----------------
SEEDS = [{seed}]   # this notebook runs ONE seed
PLAN  = "full"   # "full" = option 4 (both backbones); "all" = main backbone only; "core" = minimum
OUT   = "/kaggle/working/runs"
"""),
    ("code", """# ---------------- install the BanglaBERT text normalizer (csebuetnlp) ----------------
# Required by the BanglaBERT model card. Licensed CC BY-NC-SA 4.0, therefore installed, not bundled.
!pip install -q git+https://github.com/csebuetnlp/normalizer
from normalizer import normalize
print(normalize("খাবারের   মান ভালো ছিল!"))
"""),
    ("code", """# ---------------- copy the repository from the attached Dataset ----------------
import glob, os, shutil
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
WORK = "/kaggle/working/repo"
if not os.path.exists(WORK):
    hits = glob.glob("/kaggle/input/**/src/run_experiment.py", recursive=True)
    assert hits, "Repository not found: attach the Dataset that contains src/run_experiment.py"
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), WORK)
os.chdir(WORK)
print("repository:", sorted(os.listdir()))
"""),
    ("code", """# ---------------- environment + data integrity check ----------------
import json, sys, torch, transformers
sys.path.insert(0, "src")
from common import sha256_of
print("torch", torch.__version__, "| transformers", transformers.__version__)
assert torch.cuda.is_available(), "Turn on the GPU T4 x2 accelerator in the notebook settings."
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))
    torch.zeros(1, device=f"cuda:{i}")  # fails early if this PyTorch build does not support the GPU
import os
assert os.path.exists("data/dataset_version.json"), (
    "This is the OLD data (version 1). Upload the new rl_banglabert_absa_v2_repo.zip "
    "as a new version of your Kaggle dataset, then run again.")
ver = json.load(open("data/dataset_version.json", encoding="utf-8"))
for f, h in ver["sha256"].items():
    path = f"data/processed_data/{f}" if f in ("train.csv", "val.csv", "test.csv") else f"data/{f}"
    assert sha256_of(path) == h, f"{path} differs from dataset version {ver['dataset_version']}"
print("dataset version", ver["dataset_version"], "| reviews", ver["reviews_v2"], "| splits", ver["split_sizes_v2"])
manifest = json.load(open("data/adversarial_v2/manifest.json", encoding="utf-8"))
for f, h in manifest["sha256"].items():
    assert sha256_of(f"data/adversarial_v2/{f}") == h, f"{f} differs from the released version"
print("data files match manifest:", list(manifest["sha256"]))
print("leakage checks:", manifest["leakage_checks"])
print("label-preservation audit (test):", manifest["label_preservation_audit"]["adv_test"])
"""),
    ("code", """# ---------------- run (resumable: finished runs are skipped) ----------------
# Progress lines appear here; the full output of every run is in runs/logs/<run>.console.txt
seeds = " ".join(map(str, SEEDS))
!python src/run_all.py --plan {PLAN} --seeds {seeds} --data_dir data --out_dir {OUT}
"""),
    ("code", """# ---------------- report from whatever has finished ----------------
!python src/aggregate.py --runs_dir {OUT} > {OUT}/aggregate_output.txt 2>&1; tail -n 60 {OUT}/aggregate_output.txt
"""),
    ("code", """# ---------------- package results + logs (no model weights) for download ----------------
import zipfile
name = f"/kaggle/working/rl_banglabert_v2_runs_seed-{'-'.join(map(str, SEEDS))}.zip"
with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ("results", "logs", "report"):
        for p in glob.glob(os.path.join(OUT, sub, "**", "*"), recursive=True):
            if os.path.isfile(p):
                z.write(p, os.path.relpath(p, os.path.dirname(OUT)))
    if os.path.exists(os.path.join(OUT, "aggregate_output.txt")):
        z.write(os.path.join(OUT, "aggregate_output.txt"), "runs/aggregate_output.txt")
print("download:", name, f"({os.path.getsize(name) / 1e6:.1f} MB)")
# keep the saved output small: model weights and the repository copy are not needed afterwards
shutil.rmtree(os.path.join(OUT, "checkpoints"), ignore_errors=True)
os.chdir("/kaggle/working")
shutil.rmtree(WORK, ignore_errors=True)
"""),
]


def build(seed):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(keepends=True)}]
    for kind, src in CELLS:
        src = src.replace("{seed}", str(seed))
        cells.append({"cell_type": kind, "metadata": {}, "execution_count": None, "outputs": [],
                      "source": src.splitlines(keepends=True)})
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                         "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "rl_banglabert_v2_kaggle.ipynb")
    seeds = [int(x) for x in sys.argv[2:]] or [42]
    for s in seeds:
        path = out if len(seeds) == 1 else out.replace(".ipynb", f"_seed{s}.ipynb")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(build(s), f, indent=1, ensure_ascii=False)
        print("wrote", path)
