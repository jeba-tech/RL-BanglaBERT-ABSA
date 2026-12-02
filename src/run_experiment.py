"""Run one experiment for one seed and write a complete, self-describing result file.

    python src/run_experiment.py --exp baseline --seed 42 --data_dir data --out_dir runs
    python src/run_experiment.py --exp rl       --seed 42 --data_dir data --out_dir runs

Hybrid experiments (rl, aug_ce, ...) start from the SAME seed's supervised
checkpoint, so run the supervised experiment of a seed first (run_all.py does
this automatically). Finished runs are skipped unless --force is given.

Every number in the paper must come from these JSON files (via aggregate.py);
nothing is typed in by hand.
"""
import argparse
import copy
import os
import platform
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (NUM_ASPECTS, NUM_SENTIMENTS, get_text_normalizer, load_json,  # noqa: E402
                    load_splits, make_loader, normalize_splits, save_json, set_seed, sha256_of)
from experiments import EXPERIMENTS, resolve  # noqa: E402
from evaluate import evaluate_on_test, summary_line  # noqa: E402
from models import ABSAModel, count_parameters, init_from_supervised  # noqa: E402
from train import train_hybrid, train_supervised  # noqa: E402

DEFAULTS = dict(
    # supervised recipe (identical for every backbone, for a fair comparison)
    epochs=10, lr=1e-5, batch_size=16, warmup_ratio=0.1,
    weight_decay=0.01, max_grad_norm=1.0, dropout=0.1, max_length=128,
    # hybrid CE + PPO recipe
    rl_epochs=20, rl_lr=5e-6, rl_batch_size=32, kl_coef=0.4, clip_range=0.1, ppo_epochs=4,
    value_coef=0.5, entropy_coef=0.01, clean_reward_scale=1.8, adversarial_reward_scale=1.2,
    margin_bonus=0.15, patience=8, clean_acc_tolerance=0.01,
    eval_batch_size=64,
)

SMOKE_BACKBONE = "hf-internal-testing/tiny-random-BertModel"


def subsample_for_smoke(splits, seed=0):  # fixed subset: identical items for every seed
    s = dict(splits)
    s["train"] = splits["train"].sample(96, random_state=seed)
    s["val"] = splits["val"].sample(48, random_state=seed)
    s["test"] = splits["test"].sample(48, random_state=seed)
    s["adv_train"] = splits["adv_train"].sample(32, random_state=seed)
    s["adv_val"] = splits["adv_val"][splits["adv_val"]["source_review_id"].isin(s["val"]["review_id"])]
    s["adv_test"] = splits["adv_test"][splits["adv_test"]["source_review_id"].isin(s["test"]["review_id"])]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep_checkpoint", action="store_true",
                    help="also save the hybrid model weights (supervised ones are always saved)")
    ap.add_argument("--smoke", action="store_true", help="tiny model + tiny data, CPU friendly")
    args = ap.parse_args()

    spec = resolve(args.exp)
    cfg = dict(DEFAULTS, **spec.get("overrides", {}))
    cfg.update({k: spec[k] for k in ("clean_objective", "adv_objective") if k in spec})
    # The normalizer follows the REAL backbone, also in smoke mode, so the smoke test covers it.
    normalizer = get_text_normalizer(spec["backbone"])
    if args.smoke:
        cfg.update(epochs=2, rl_epochs=2, ppo_epochs=2, patience=2)
        spec["backbone"] = SMOKE_BACKBONE
        args.num_workers = 0

    tag = f"{args.exp}_seed{args.seed}"
    res_path = os.path.join(args.out_dir, "results", f"{tag}.json")
    ckpt_path = os.path.join(args.out_dir, "checkpoints", f"{tag}.pt")
    log_path = os.path.join(args.out_dir, "logs", f"{tag}.log")
    if os.path.exists(res_path) and not args.force:
        print(f"[skip] {res_path} exists")
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logf = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"=== {tag}: {spec['label']} | backbone={spec['backbone']} | device={device}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec["backbone"])
    splits = load_splits(args.data_dir)
    assert splits["test"]["review_id"].is_unique
    if args.smoke:
        splits = subsample_for_smoke(splits)
    norm_info = normalize_splits(splits, normalizer)
    if norm_info:
        log(f"  text normalizer: {norm_info['name']} ({norm_info['changed_texts']} of "
            f"{norm_info['total_texts']} texts changed)")
    nw = args.num_workers
    t_start = time.time()

    set_seed(args.seed)
    if spec["kind"] == "supervised":
        model = ABSAModel(spec["backbone"], NUM_ASPECTS, NUM_SENTIMENTS, cfg["dropout"],
                          spec["use_layernorm"], value_head=False).to(device)
        train_loader = make_loader(splits["train"], tokenizer, cfg["batch_size"], True, args.seed, nw)
        val_loader = make_loader(splits["val"], tokenizer, cfg["eval_batch_size"], False, num_workers=nw)
        out = train_supervised(model, train_loader, val_loader, cfg, device, log)
        model.load_state_dict(out["best_state"])
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({"model_state_dict": out["best_state"], "best_epoch": out["best_epoch"],
                    "best_val_joint_acc": out["best_val_joint_acc"], "backbone": spec["backbone"],
                    "use_layernorm": spec["use_layernorm"]}, ckpt_path)
        transfer, floor = None, None
    else:
        parent_tag = f"{spec['init']}_seed{args.seed}"
        parent_ckpt = os.path.join(args.out_dir, "checkpoints", f"{parent_tag}.pt")
        parent_res = os.path.join(args.out_dir, "results", f"{parent_tag}.json")
        if not (os.path.exists(parent_ckpt) and os.path.exists(parent_res)):
            raise SystemExit(f"Run '{spec['init']}' for seed {args.seed} first ({parent_ckpt} missing).")
        state = torch.load(parent_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        model = ABSAModel(spec["backbone"], NUM_ASPECTS, NUM_SENTIMENTS, cfg["dropout"],
                          spec["use_layernorm"], value_head=True)
        transfer = init_from_supervised(model, state)
        log(f"  weight transfer: {transfer['transferred_tensors']} tensors from {parent_tag}; "
            f"new: {transfer['new_tensor_names']}")
        model.to(device)
        ref = copy.deepcopy(model).eval()           # frozen reference = the trained baseline
        for p in ref.parameters():
            p.requires_grad_(False)
        floor = load_json(parent_res)["best_val_joint_acc"] - cfg["clean_acc_tolerance"]

        bs = cfg["rl_batch_size"]
        clean_loader = make_loader(splits["train"], tokenizer, bs, True, args.seed, nw)
        adv_loader = make_loader(splits["adv_train"], tokenizer, bs, True, args.seed + 1, nw)
        val_clean = make_loader(splits["val"], tokenizer, cfg["eval_batch_size"], False, num_workers=nw)
        val_adv = make_loader(splits["adv_val"], tokenizer, cfg["eval_batch_size"], False, num_workers=nw)
        out = train_hybrid(model, ref, clean_loader, adv_loader, val_clean, val_adv, cfg, device, floor, log)
        model.load_state_dict(out["best_state"])
        del ref
        if args.keep_checkpoint:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save({"model_state_dict": out["best_state"], "best_epoch": out["best_epoch"]}, ckpt_path)

    test = evaluate_on_test(model, tokenizer, splits, device, cfg["eval_batch_size"], nw)
    log(f"  best epoch {out['best_epoch']} | TEST: {summary_line(test)}")

    import transformers
    result = {
        "experiment": args.exp, "seed": args.seed, "label": spec["label"], "kind": spec["kind"],
        "backbone": spec["backbone"], "use_layernorm": spec["use_layernorm"],
        "text_normalizer": norm_info,
        "init_from": spec.get("init"), "config": cfg, "smoke": args.smoke,
        "num_parameters": count_parameters(model), "weight_transfer": transfer,
        "clean_acc_floor": floor, "best_epoch": out["best_epoch"],
        "best_val_joint_acc": out.get("best_val_joint_acc"),
        "best_selection_score": out.get("best_selection_score"),
        "history": out["history"], "test": test,
        "runtime_seconds": time.time() - t_start,
        "data_sha256": {f: sha256_of(os.path.join(args.data_dir, "adversarial_v2", f))
                        for f in ("adv_train.csv", "adv_val.csv", "adv_test.csv")},
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    save_json(result, res_path)
    log(f"  wrote {res_path} ({result['runtime_seconds'] / 60:.1f} min)")
    logf.close()


if __name__ == "__main__":
    main()
