"""Training loops: supervised CE fine-tuning and hybrid CE + PPO fine-tuning.

Fixes vs v1
-----------
* PPO: v1 computed ``old_log_probs = log_probs.detach()`` from the SAME forward
  pass, so the ratio was always exactly 1 and clipping never happened (it was
  a one-step policy gradient). Here a rollout is taken first (no grad), its
  log-probs are stored, and the policy is then updated for ``ppo_epochs``
  passes with the clipped surrogate. Dropout is disabled during the PPO step
  so that old and new log-probs come from the same function.
* Reward scale: v1's clean scale (1.8) was never used, because rewards were only
  computed on adversarial batches. The scale now only matters in the
  ``rl_ppo_only`` ablation, where clean batches also receive PPO updates.
* KL reference: the reference is now the full trained baseline (all weights).
* The adversarial loader is re-shuffled every pass (``itertools.cycle`` in v1
  replayed the identical batches every epoch).
* Checkpoint selection uses the perturbed VALIDATION set (adv_val), never test.
* The selection floor is ``baseline best val joint acc - tolerance``, computed
  per seed. v1 described this as a fixed 0.9254, which was not true.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from common import classification_metrics
from models import cpu_state_dict, predict


def _val_metrics(model, loader, device):
    ap, sp, at, st = predict(model, loader, device)
    return classification_metrics(at, ap, st, sp)


def _to(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


# =============================================================================
# Supervised fine-tuning (baseline, mBERT, LayerNorm-free baseline)
# =============================================================================
def train_supervised(model, train_loader, val_loader, cfg, device, log=print):
    opt = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = len(train_loader) * cfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total), total)
    ce = nn.CrossEntropyLoss()

    history, best_acc, best_state, best_epoch = [], -1.0, None, -1
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, losses, correct, seen = time.time(), [], 0, 0
        for b in train_loader:
            b = _to(b, device)
            a, s, _ = model(b["input_ids"], b["attention_mask"])
            loss = ce(a, b["aspect_label"]) + ce(s, b["sentiment_label"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            opt.step()
            sched.step()
            losses.append(loss.item())
            correct += ((a.argmax(-1) == b["aspect_label"]) & (s.argmax(-1) == b["sentiment_label"])).sum().item()
            seen += len(b["aspect_label"])
        train_time = time.time() - t0
        val = _val_metrics(model, val_loader, device)
        row = {
            "epoch": epoch, "train_loss": float(np.mean(losses)), "train_joint_acc": correct / seen,
            "val_joint_acc": val["joint_acc"], "val_joint_macro_f1": val["joint_macro_f1"],
            "epoch_train_seconds": train_time,
        }
        improved = val["joint_acc"] > best_acc
        if improved:
            best_acc, best_state, best_epoch = val["joint_acc"], cpu_state_dict(model), epoch
        row["saved"] = improved
        history.append(row)
        log(f"  epoch {epoch:2d} | loss {row['train_loss']:.4f} | train acc {row['train_joint_acc']:.4f} | "
            f"val acc {val['joint_acc']:.4f} | val F1 {val['joint_macro_f1']:.4f} | "
            f"{train_time:.0f}s{'  *saved' if improved else ''}")
    return {"history": history, "best_state": best_state, "best_epoch": best_epoch, "best_val_joint_acc": best_acc}


# =============================================================================
# Hybrid CE + PPO fine-tuning (RL-BanglaBERT, controls and ablations)
# =============================================================================
def _infinite(loader):
    while True:  # a fresh iterator per pass => a new shuffle every pass
        for b in loader:
            yield b


class HybridTrainer:
    def __init__(self, model, ref_model, cfg, device):
        self.model, self.ref, self.cfg, self.device = model, ref_model, cfg, device
        self.opt = AdamW(model.parameters(), lr=cfg["rl_lr"], weight_decay=cfg["weight_decay"])
        self.ce = nn.CrossEntropyLoss()

    # KL(pi_ref || pi_theta), averaged over the aspect and sentiment heads.
    def kl_to_ref(self, ids, mask, a_logits, s_logits):
        if self.cfg["kl_coef"] == 0:
            return torch.zeros((), device=self.device)
        with torch.no_grad():
            ra, rs, _ = self.ref(ids, mask)
        kl_a = F.kl_div(F.log_softmax(a_logits, -1), F.log_softmax(ra, -1), log_target=True, reduction="batchmean")
        kl_s = F.kl_div(F.log_softmax(s_logits, -1), F.log_softmax(rs, -1), log_target=True, reduction="batchmean")
        return 0.5 * (kl_a + kl_s)

    def _step(self, loss):
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["max_grad_norm"])
        self.opt.step()

    # ---- supervised step: L = CE_aspect + CE_sentiment + lambda_KL * KL -------
    def ce_update(self, b):
        self.model.train()
        b = _to(b, self.device)
        a, s, _ = self.model(b["input_ids"], b["attention_mask"])
        ce = self.ce(a, b["aspect_label"]) + self.ce(s, b["sentiment_label"])
        kl = self.kl_to_ref(b["input_ids"], b["attention_mask"], a, s)
        self._step(ce + self.cfg["kl_coef"] * kl)
        return {"ce_loss": ce.item(), "kl": kl.item()}

    # ---- reward (Eq. 3 of the paper) ---------------------------------------
    def rewards(self, a_act, a_lab, s_act, s_lab, is_adv, conf):
        a_ok = (a_act == a_lab).float()
        s_ok = (s_act == s_lab).float()
        both = a_ok * s_ok
        scale = torch.where(is_adv.bool(),
                            torch.full_like(is_adv, self.cfg["adversarial_reward_scale"]),
                            torch.full_like(is_adv, self.cfg["clean_reward_scale"]))
        r = (a_ok + s_ok + both) * scale
        r = r + self.cfg["margin_bonus"] * both * conf
        r = r - 0.5 * (1 - a_ok) * (1 - s_ok)
        return r

    # ---- PPO step -----------------------------------------------------------
    def ppo_update(self, b):
        cfg = self.cfg
        b = _to(b, self.device)
        ids, mask = b["input_ids"], b["attention_mask"]
        self.model.eval()  # dropout off: rollout and update use the same policy function

        with torch.no_grad():  # ---- rollout
            a, s, v = self.model(ids, mask)
            a_dist, s_dist = Categorical(logits=a), Categorical(logits=s)
            a_act, s_act = a_dist.sample(), s_dist.sample()
            old_logp = a_dist.log_prob(a_act) + s_dist.log_prob(s_act)
            conf = 0.5 * (a_dist.probs.gather(1, a_act[:, None]).squeeze(1)
                          + s_dist.probs.gather(1, s_act[:, None]).squeeze(1))
            R = self.rewards(a_act, b["aspect_label"], s_act, b["sentiment_label"], b["is_adversarial"], conf)
            adv = R - v
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        stats = []
        for _ in range(cfg["ppo_epochs"]):  # ---- clipped-surrogate updates
            a, s, v = self.model(ids, mask)
            a_dist, s_dist = Categorical(logits=a), Categorical(logits=s)
            logp = a_dist.log_prob(a_act) + s_dist.log_prob(s_act)
            ratio = torch.exp(logp - old_logp)
            surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - cfg["clip_range"], 1 + cfg["clip_range"]) * adv)
            policy_loss = -surr.mean()
            value_loss = ((R - v) ** 2).mean()
            entropy = (a_dist.entropy() + s_dist.entropy()).mean()
            kl = self.kl_to_ref(ids, mask, a, s)
            loss = policy_loss + cfg["value_coef"] * value_loss - cfg["entropy_coef"] * entropy + cfg["kl_coef"] * kl
            self._step(loss)
            with torch.no_grad():
                stats.append({
                    "policy_loss": policy_loss.item(), "value_loss": value_loss.item(),
                    "entropy": entropy.item(), "kl": kl.item(),
                    "clip_frac": ((ratio - 1).abs() > cfg["clip_range"]).float().mean().item(),
                    "approx_kl_old": (old_logp - logp).mean().item(),
                })
        self.model.train()
        out = {k: float(np.mean([x[k] for x in stats])) for k in stats[0]}
        out["reward_mean"] = R.mean().item()
        out["ppo_loss"] = out["policy_loss"] + cfg["value_coef"] * out["value_loss"] - cfg["entropy_coef"] * out["entropy"]
        return out


def train_hybrid(model, ref_model, clean_loader, adv_loader, val_clean_loader, val_adv_loader,
                 cfg, device, floor, log=print):
    """cfg['clean_objective'] in {'ce','ppo'}; cfg['adv_objective'] in {'ppo','ce','none'}.

    rl              : clean=ce,  adv=ppo   (proposed RL-BanglaBERT)
    aug_ce          : clean=ce,  adv=ce    (same data, no RL -> isolates the RL effect)
    continue_clean  : clean=ce,  adv=none  (same extra training, no perturbed data)
    rl_ppo_only     : clean=ppo, adv=ppo   (ablation: no supervised CE step)
    """
    trainer = HybridTrainer(model, ref_model, cfg, device)
    adv_iter = _infinite(adv_loader) if cfg["adv_objective"] != "none" else None

    def evaluate(epoch, extra):
        vc = _val_metrics(model, val_clean_loader, device)
        va = _val_metrics(model, val_adv_loader, device)
        row = {"epoch": epoch, **extra,
               "val_clean_joint_acc": vc["joint_acc"], "val_clean_joint_macro_f1": vc["joint_macro_f1"],
               "val_adv_joint_acc": va["joint_acc"], "val_adv_joint_macro_f1": va["joint_macro_f1"],
               "val_robustness": va["joint_acc"] / max(vc["joint_acc"], 1e-8),
               "selection_score": 0.5 * (vc["joint_acc"] + va["joint_acc"]),
               "meets_floor": vc["joint_acc"] >= floor}
        return row

    # Epoch 0 = the initial (baseline) weights. It is a valid candidate, so if
    # fine-tuning never helps, the selected model is honestly the starting one.
    row0 = evaluate(0, {})
    history = [row0]
    best_score = row0["selection_score"] if row0["meets_floor"] else -1.0
    best_state = cpu_state_dict(model) if row0["meets_floor"] else None
    best_epoch = 0 if row0["meets_floor"] else -1
    row0["saved"] = row0["meets_floor"]
    log(f"  epoch  0 | val clean {row0['val_clean_joint_acc']:.4f} | val adv {row0['val_adv_joint_acc']:.4f} | floor {floor:.4f}")

    patience = 0
    for epoch in range(1, cfg["rl_epochs"] + 1):
        t0 = time.time()
        ce_stats, ppo_stats = [], []
        for clean_b in clean_loader:
            if cfg["clean_objective"] == "ce":
                ce_stats.append(trainer.ce_update(clean_b))
            else:
                ppo_stats.append(trainer.ppo_update(clean_b))
            if adv_iter is not None:
                adv_b = next(adv_iter)
                if cfg["adv_objective"] == "ppo":
                    ppo_stats.append(trainer.ppo_update(adv_b))
                else:
                    ce_stats.append(trainer.ce_update(adv_b))
        train_time = time.time() - t0
        extra = {"epoch_train_seconds": train_time}
        for k in (ce_stats[0] if ce_stats else {}):          # ce_loss, kl
            extra[k] = float(np.mean([x[k] for x in ce_stats]))
        for k in (ppo_stats[0] if ppo_stats else {}):        # -> ppo_policy_loss, ppo_kl, ...
            key = k if k.startswith("ppo_") else "ppo_" + k
            extra[key] = float(np.mean([x[k] for x in ppo_stats]))
        row = evaluate(epoch, extra)

        improved = row["meets_floor"] and row["selection_score"] > best_score
        if improved:
            best_score, best_state, best_epoch, patience = row["selection_score"], cpu_state_dict(model), epoch, 0
        else:
            patience += 1
        row["saved"] = improved
        history.append(row)
        log(f"  epoch {epoch:2d} | ce {extra.get('ce_loss', float('nan')):.4f} | "
            f"ppo {extra.get('ppo_loss', float('nan')):.4f} | kl {extra.get('kl', extra.get('ppo_kl', 0.0)):.4f} | "
            f"val clean {row['val_clean_joint_acc']:.4f} | val adv {row['val_adv_joint_acc']:.4f} | "
            f"score {row['selection_score']:.4f} | {train_time:.0f}s"
            f"{'  *saved' if improved else ('  (below floor)' if not row['meets_floor'] else '')}")
        if patience >= cfg["patience"]:
            log(f"  early stopping after epoch {epoch} (patience {cfg['patience']})")
            break

    if best_state is None:  # cannot happen unless the floor is above the initial model
        raise RuntimeError("No epoch met the clean-accuracy floor.")
    return {"history": history, "best_state": best_state, "best_epoch": best_epoch,
            "best_selection_score": best_score, "floor": floor}
