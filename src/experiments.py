"""Experiment registry and run plans (no heavy imports, shared by run_experiment / run_all / aggregate).

Two Bangla backbones are evaluated:

* main backbone   : BanglaBERT, csebuetnlp/banglabert (Bhattacharjee et al., Findings of NAACL 2022),
                    an ELECTRA-base discriminator. It requires the csebuetnlp text normalizer.
                    Experiment names WITHOUT a prefix ("baseline", "rl", ...) use this backbone.
* second backbone : Bangla-BERT, sagorsarker/bangla-bert-base (Sarker, 2020), a BERT-base model.
                    Experiment names with the prefix "sagor_" use this backbone. It is used to show
                    that the method is not specific to one encoder.

mBERT (bert-base-multilingual-cased) is the multilingual reference.

Every hybrid experiment (CE + PPO, or a control) starts from the SAME seed's supervised
checkpoint of its own family ("init").
"""

MAIN_BACKBONE = "csebuetnlp/banglabert"
SECOND_BACKBONE = "sagorsarker/bangla-bert-base"
MBERT_BACKBONE = "bert-base-multilingual-cased"

# Backbones whose authors require a text normalizer before tokenisation.
NEEDS_NORMALIZER = {MAIN_BACKBONE}

BACKBONE_NAMES = {
    MAIN_BACKBONE: "BanglaBERT",
    SECOND_BACKBONE: "Bangla-BERT (Sarker)",
    MBERT_BACKBONE: "mBERT",
}


def _family(prefix: str, backbone: str) -> dict:
    """The supervised baseline of one backbone plus every hybrid run built on it."""
    p, bb = prefix, BACKBONE_NAMES[backbone]
    rl_name = "RL-BanglaBERT" if backbone == MAIN_BACKBONE else f"RL-{bb}"
    return {
        f"{p}baseline": dict(kind="supervised", backbone=backbone, use_layernorm=True,
                             label=f"{bb} (CE)"),
        f"{p}rl": dict(kind="hybrid", init=f"{p}baseline", clean_objective="ce", adv_objective="ppo",
                       label=f"{rl_name} (CE + PPO)"),
        # controls: is it the RL, or just the extra data / extra training?
        f"{p}aug_ce": dict(kind="hybrid", init=f"{p}baseline", clean_objective="ce", adv_objective="ce",
                           label=f"{bb}: augmentation control (CE on perturbed data, no RL)"),
        f"{p}continue_clean": dict(kind="hybrid", init=f"{p}baseline", clean_objective="ce", adv_objective="none",
                                   label=f"{bb}: continued clean fine-tuning (no perturbed data)"),
        # ablations
        f"{p}rl_no_kl": dict(kind="hybrid", init=f"{p}baseline", clean_objective="ce", adv_objective="ppo",
                             overrides=dict(kl_coef=0.0), label=f"{rl_name} without KL"),
        f"{p}rl_ppo_only": dict(kind="hybrid", init=f"{p}baseline", clean_objective="ppo", adv_objective="ppo",
                                label=f"{rl_name}, PPO on all batches (no CE)"),
        f"{p}baseline_noln": dict(kind="supervised", backbone=backbone, use_layernorm=False,
                                  label=f"{bb} (CE), no LayerNorm in heads"),
        f"{p}rl_noln": dict(kind="hybrid", init=f"{p}baseline_noln", clean_objective="ce", adv_objective="ppo",
                            label=f"{rl_name}, no LayerNorm in heads"),
    }


EXPERIMENTS = {}
EXPERIMENTS.update(_family("", MAIN_BACKBONE))
EXPERIMENTS.update(_family("sagor_", SECOND_BACKBONE))
EXPERIMENTS["mbert"] = dict(kind="supervised", backbone=MBERT_BACKBONE, use_layernorm=True, label="mBERT (CE)")


def resolve(exp_name: str) -> dict:
    spec = dict(EXPERIMENTS[exp_name])
    if spec["kind"] == "hybrid":
        parent = EXPERIMENTS[spec["init"]]
        spec["backbone"] = parent["backbone"]
        spec["use_layernorm"] = parent["use_layernorm"]
    return spec


def parent_of(exp_name: str):
    return EXPERIMENTS[exp_name].get("init")


# Plans, in PRIORITY order: if a session runs out of time, the most important runs exist.
PLANS = {
    "core": ["baseline", "rl", "aug_ce", "mbert"],
    "controls": ["continue_clean"],
    "ablations": ["rl_no_kl", "rl_ppo_only", "baseline_noln", "rl_noln"],
    "second": ["sagor_baseline", "sagor_rl", "sagor_aug_ce"],
}
PLANS["all"] = PLANS["core"] + PLANS["controls"] + PLANS["ablations"]
# Option 4 of the revision: everything on the main backbone + the core runs on the second one.
PLANS["full"] = PLANS["core"] + PLANS["second"] + PLANS["controls"] + PLANS["ablations"]
