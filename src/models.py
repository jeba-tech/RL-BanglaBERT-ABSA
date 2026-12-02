"""Model definitions.

One class is used for every model (baseline, mBERT, RL-BanglaBERT and all
controls/ablations) so that comparisons differ only in what is being tested.

Fix vs v1: the v1 baseline head was Dropout-Linear-ReLU-Dropout-Linear while
the RL head inserted a LayerNorm, which shifted the layer indices. As a result
the baseline's final classification layers were silently NOT copied into the
RL model ("203/215 weights"), and the frozen KL reference model was a copy of
that partly random network. Here baseline and RL share the identical head, and
``init_from_supervised`` asserts that every baseline weight is transferred.
"""
import torch
import torch.nn as nn
from transformers import AutoModel


def make_head(hidden: int, out_dim: int, dropout: float, use_layernorm: bool) -> nn.Sequential:
    layers = [nn.Dropout(dropout), nn.Linear(hidden, hidden // 2)]
    if use_layernorm:
        layers.append(nn.LayerNorm(hidden // 2))
    layers += [nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, out_dim)]
    return nn.Sequential(*layers)


class ABSAModel(nn.Module):
    """Encoder -> [CLS] -> aspect head, sentiment head, (optional) value head."""

    def __init__(self, backbone: str, num_aspects: int, num_sentiments: int,
                 dropout: float = 0.1, use_layernorm: bool = True, value_head: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone)
        h = self.encoder.config.hidden_size
        self.aspect_head = make_head(h, num_aspects, dropout, use_layernorm)
        self.sentiment_head = make_head(h, num_sentiments, dropout, use_layernorm)
        self.value_head = (
            nn.Sequential(nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h // 2, 1))
            if value_head else None
        )

    def forward(self, input_ids, attention_mask):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        values = self.value_head(cls).squeeze(-1) if self.value_head is not None else None
        return self.aspect_head(cls), self.sentiment_head(cls), values


def init_from_supervised(model: ABSAModel, state_dict: dict) -> dict:
    """Load a trained supervised checkpoint into a (value-head) model.

    Fails if any checkpoint weight cannot be loaded, or if anything other than
    the value head is left uninitialised.
    """
    result = model.load_state_dict(state_dict, strict=False)
    missing, unexpected = list(result.missing_keys), list(result.unexpected_keys)
    bad_missing = [k for k in missing if not k.startswith("value_head.")]
    if unexpected or bad_missing:
        raise RuntimeError(f"Weight transfer failed. unexpected={unexpected} missing={bad_missing}")
    return {
        "transferred_tensors": len(state_dict),
        "new_tensors": len(missing),
        "new_tensor_names": missing,
    }


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def cpu_state_dict(model: nn.Module) -> dict:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


@torch.no_grad()
def predict(model: nn.Module, loader, device):
    """Return numpy arrays (aspect_pred, sentiment_pred, aspect_true, sentiment_true)."""
    import numpy as np

    was_training = model.training
    model.eval()
    ap, sp, at, st = [], [], [], []
    for b in loader:
        a, s, _ = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        ap.append(a.argmax(-1).cpu().numpy())
        sp.append(s.argmax(-1).cpu().numpy())
        at.append(b["aspect_label"].numpy())
        st.append(b["sentiment_label"].numpy())
    model.train(was_training)
    return tuple(np.concatenate(x) for x in (ap, sp, at, st))
