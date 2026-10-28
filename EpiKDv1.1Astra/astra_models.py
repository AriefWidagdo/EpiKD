"""Astra model heads and training; the reference encoder lives in epikd_base."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import epikd_base as base

# Five reference backbones plus three explicitly named head experiments.
NEURAL_MODELS = {
    "gru": ("gru", "scale_nb"),
    "transformer": ("transformer", "scale_nb"),
    "scalar_decay": ("scalar_decay", "scale_nb"),
    "kda": ("kda", "scale_nb"),
    "kda_noconv": ("kda_noconv", "scale_nb"),
    "gru_persistence": ("gru", "persistence_nb"),
    "kda_persistence": ("kda", "persistence_nb"),
    "kda_quantile": ("kda", "quantile"),
    "gru_bce": ("gru", "scale_nb"),
    "kda_bce": ("kda", "scale_nb"),
}
BCE_MODELS = {"gru_bce", "kda_bce"}
ALL_MODELS = ["last_obs_naive", "seasonal_naive", "tree", *[m for m in NEURAL_MODELS if m not in BCE_MODELS]]
AVAILABLE_MODELS = ["last_obs_naive", "seasonal_naive", "tree", *NEURAL_MODELS]
LEVELS = tuple(float(x) for x in base.QUANTILE_LEVELS)


def add_persistence(bundle, prep):
    """Use only the masked history. Preserve zeros; use training medians if empty."""
    hist = np.asarray(bundle["hist_cases"], dtype=np.float32)
    valid = np.isfinite(hist)
    has = valid.any(axis=1)
    last = hist.shape[1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    values = np.zeros((len(hist), 3), dtype=np.float32)
    values[has] = hist[np.arange(len(hist))[has], last[has], None]
    for i in np.flatnonzero(~has):
        for h in range(3):
            values[i, h] = base.last_obs_point(bundle, int(i), h, prep)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Persistence baseline must contain finite nonnegative counts")
    bundle["persistence"] = values
    return values


class AstraModel(base.EpiKD):
    """Reference encoders with an NB scale, NB persistence, or quantile head."""

    def __init__(self, *, head_type="scale_nb", persistence_floor=0.1, **kwargs):
        if head_type not in {"scale_nb", "persistence_nb", "quantile"}:
            raise ValueError(f"Unknown head type: {head_type}")
        if not math.isfinite(persistence_floor) or persistence_floor <= 0:
            raise ValueError("persistence_floor must be positive and finite")
        super().__init__(**kwargs)
        self.head_type = head_type
        self.persistence_floor = float(persistence_floor)
        if head_type == "persistence_nb":
            for head in self.heads:
                with torch.no_grad():
                    # At initialization delta is exactly zero for every input.
                    head[-1].weight[0].zero_()
                    head[-1].bias[0].zero_()
        elif head_type == "quantile":
            # Positive increments enforce nonnegative, ordered quantiles.
            increments = (0.05, 0.10, 0.20, 0.30, 0.35, 0.50, 0.80)
            for head in self.heads:
                layer = nn.Linear(32, len(LEVELS))
                with torch.no_grad():
                    layer.weight.normal_(0, 0.01)
                    layer.bias.copy_(torch.tensor([base._inv_softplus(x) for x in increments]))
                head[-1] = layer

    def forward(self, x, static, future_calendar, count_scale, persistence=None, origin_pop=None):
        parts = [self.region_emb(static["region"]), self.province_emb(static["province"])]
        if static.get("cont") is not None and static["cont"].shape[-1] > 0:
            parts.append(static["cont"])
        h = self.drop(self.input_proj(x) + self.static_proj(torch.cat(parts, dim=-1)).unsqueeze(1))
        if self.base_backbone in ("kda", "scalar_decay", "kda_noconv"):
            for block in self.blocks:
                h = block(h)
            rep = self.final_norm(h)[:, -1]
        elif self.base_backbone == "gru":
            h, _ = self.gru(h)
            rep = self.final_norm(self.gru_out_proj(h[:, -1]))
        else:
            length = h.shape[1]
            mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=h.device), diagonal=1)
            h = self.transformer(h + self.pos[:, :length], mask=mask)
            rep = self.final_norm(h[:, -1])
        raw = torch.stack([
            head(torch.cat([rep, future_calendar[:, i]], dim=-1))
            for i, head in enumerate(self.heads)
        ], dim=1)
        scale = count_scale.view(-1, 1).to(raw.dtype)
        if self.use_pop_offset and origin_pop is not None and self.head_type == "scale_nb":
            pop = origin_pop.view(-1, 1).to(raw.dtype) / 100000.0
            scale = torch.where(torch.isfinite(pop) & (pop > 0), pop.clamp_min(1e-3), scale)
        if self.head_type == "quantile":
            q = torch.cumsum(F.softplus(raw), dim=-1) * scale.unsqueeze(-1)
            return {"quantiles": q}
        if self.head_type == "persistence_nb":
            if persistence is None:
                raise ValueError("persistence_nb requires a masked as-of persistence baseline")
            # Bound log corrections to avoid exp overflow; record this constraint in the runbook.
            mu = persistence.to(raw.dtype).clamp_min(self.persistence_floor) * torch.exp(raw[..., 0].clamp(-15.0, 15.0))
        else:
            mu = 1e-6 + scale * F.softplus(raw[..., 0])
        result = {"mu": mu, "kappa": 1e-4 + F.softplus(raw[..., 1])}
        if self.use_aux_bce:
            result["event_logits"] = raw[..., 2]
            result["classifier_prob"] = torch.sigmoid(raw[..., 2])
        return result


def _batch(bundle, indices, device):
    b = base._tensors(bundle, indices, device)
    b["persistence"] = torch.tensor(bundle["persistence"][np.asarray(indices)], dtype=torch.float32, device=device)
    return b


def _forward(model, batch):
    static = {"region": batch["region"], "province": batch["province"], "cont": batch["cont"]}
    return model(batch["x"], static, batch["future"], batch["scale"], batch["persistence"], batch.get("origin_pop"))


def quantile_loss(y, quantiles, mask, scales, weights):
    """Scaled 7-quantile WIS with equal district/horizon minibatch weights."""
    mask = mask.bool()
    if not mask.any():
        return quantiles.sum() * 0.0
    q = quantiles[mask]
    target = y[mask].unsqueeze(-1)
    levels = torch.as_tensor(LEVELS, dtype=q.dtype, device=q.device)
    err = target - q
    pinball = torch.maximum(levels * err, (levels - 1.0) * err)
    row_wis = pinball.sum(dim=-1) / 3.5
    scale_grid = scales.view(-1, 1).expand_as(y)
    scaled = row_wis / scale_grid[mask].clamp_min(1.0)
    return (scaled * weights[mask]).sum() / max(1, y.shape[0])


def predict(model, bundle, indices, device, batch_size=512):
    model.eval()
    mus, kappas, quantiles, classifier = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(indices), batch_size):
            out = _forward(model, _batch(bundle, indices[i:i + batch_size], device))
            if "quantiles" in out:
                q = out["quantiles"].cpu().numpy()
                quantiles.append(q)
                mus.append(np.full(q.shape[:2], np.nan))
                kappas.append(np.full(q.shape[:2], np.nan))
            else:
                mu = out["mu"].cpu().numpy()
                kappa = out["kappa"].cpu().numpy()
                mus.append(mu)
                kappas.append(kappa)
                quantiles.append(base.nb_quantiles(mu, kappa))
                if "classifier_prob" in out:
                    classifier.append(out["classifier_prob"].cpu().numpy())
    if not mus:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3, 7)), None
    return np.concatenate(mus), np.concatenate(kappas), np.concatenate(quantiles), (np.concatenate(classifier) if classifier else None)


def validation_wis(model, bundle, indices, horizon_mask, device):
    if not len(indices):
        return float("inf")
    _, _, q, _ = predict(model, bundle, indices, device)
    rows = []
    for j, idx in enumerate(indices):
        for h in range(3):
            if horizon_mask[idx, h] and bundle["y_mask"][idx, h]:
                score = base.wis_per_row(bundle["y"][idx, h], q[j, h]) / max(1.0, float(bundle["count_scale"][idx]))
                rows.append((bundle["region"][idx], h, float(score)))
    if not rows:
        return float("inf")
    rh = pd.DataFrame(rows, columns=["region", "h", "score"]).groupby(["region", "h"])["score"].mean()
    return float(rh.groupby(level="h").mean().mean())


def balanced_weights(bundle, train_idx, train_hmask):
    """Equal horizon, then equal represented district, then equal observation weight."""
    counts = {}
    for idx in train_idx:
        for h in range(bundle["y"].shape[1]):
            if train_hmask[idx, h] and bundle["y_mask"][idx, h]:
                key = (str(bundle["region"][idx]), h)
                counts[key] = counts.get(key, 0) + 1
    regions_per_h = {}
    for _, h in counts:
        regions_per_h[h] = regions_per_h.get(h, 0) + 1
    if not regions_per_h:
        raise ValueError("No observed training district-horizon targets")
    weights = np.zeros_like(bundle["y"], dtype=np.float32)
    n_windows = float(len(train_idx))
    n_horizons = float(len(regions_per_h))
    for idx in train_idx:
        for h in range(bundle["y"].shape[1]):
            key = (str(bundle["region"][idx]), h)
            if train_hmask[idx, h] and bundle["y_mask"][idx, h]:
                weights[idx, h] = n_windows / (n_horizons * regions_per_h[h] * counts[key])
    return weights


def fit(model_name, bundle, masks, prep, cfg, seed, device, thresholds=None):
    if model_name not in NEURAL_MODELS:
        raise ValueError(f"Unknown neural model: {model_name}")
    backbone, head_type = NEURAL_MODELS[model_name]
    base.set_seed(seed)
    train_idx_all, train_hmask = masks["train"]
    val_idx_all, val_hmask = masks["val"]
    train_idx = base.cap_indices(train_idx_all, cfg.get("MAX_TRAIN_WINDOWS"), seed)
    val_idx = base.cap_indices(val_idx_all, cfg.get("MAX_EVAL_WINDOWS"), seed)
    if not len(train_idx) or not len(val_idx):
        raise ValueError("Training and inner-validation windows must be nonempty")
    kwargs = dict(
        feature_dim=bundle["X"].shape[-1], num_regions=prep.num_regions,
        num_provinces=prep.num_provinces, static_cont_dim=bundle["static_cont"].shape[1],
        width=int(cfg["WIDTH"]), heads=int(cfg["HEADS"]), layers=int(cfg["LAYERS"]),
        dropout=float(cfg["DROPOUT"]), backbone=backbone, lookback=int(cfg["LOOKBACK"]),
        head_type=head_type, persistence_floor=float(cfg["PERSISTENCE_FLOOR"]),
        use_pop_offset=bool(cfg.get("POPULATION_OFFSET", False)),
        use_aux_bce=model_name in BCE_MODELS,
    )
    model = AstraModel(**kwargs).to(device)
    opt = torch.optim.AdamW(base._build_optimizer_param_groups(model, float(cfg["WEIGHT_DECAY"])), lr=float(cfg["LR"]))
    weights = balanced_weights(bundle, train_idx, train_hmask)
    mask_t = torch.tensor(train_hmask & bundle["y_mask"], dtype=torch.bool, device=device)
    weights_t = torch.tensor(weights, dtype=torch.float32, device=device)
    event_labels_t, event_mask_t = None, None
    if model_name in BCE_MODELS:
        if thresholds is None or float(cfg.get("AUX_BCE_WEIGHT", 0.0)) <= 0:
            raise ValueError("BCE models require thresholds and a positive AUX_BCE_WEIGHT")
        labels = np.zeros_like(bundle["y"], dtype=np.float32)
        available = np.zeros_like(bundle["y_mask"], dtype=bool)
        for idx in train_idx:
            for h in range(3):
                month = int(bundle["target_ord"][idx, h] % 12) + 1
                threshold = thresholds.get((str(bundle["region"][idx]), month), np.nan)
                if train_hmask[idx, h] and bundle["y_mask"][idx, h] and np.isfinite(threshold):
                    labels[idx, h] = float(bundle["y"][idx, h] >= threshold)
                    available[idx, h] = True
        if not available.any():
            raise ValueError("No eligible training event labels for the auxiliary BCE head")
        event_labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
        event_mask_t = torch.tensor(available, dtype=torch.bool, device=device)
    rng = np.random.default_rng(seed)
    best, best_state, bad = float("inf"), None, 0
    curves = []
    start = time.time()
    for epoch in range(int(cfg["EPOCHS"])):
        model.train()
        order = train_idx.copy()
        rng.shuffle(order)
        total, seen = 0.0, 0
        for i in range(0, len(order), int(cfg["BATCH_SIZE"])):
            idx = order[i:i + int(cfg["BATCH_SIZE"])]
            batch = _batch(bundle, idx, device)
            out = _forward(model, batch)
            if head_type == "quantile":
                loss = quantile_loss(batch["y"], out["quantiles"], mask_t[idx], batch["scale"], weights_t[idx])
            else:
                loss = base.negative_binomial_nll(batch["y"], out["mu"], out["kappa"], mask_t[idx], weights_t[idx])
            if event_mask_t is not None:
                em = event_mask_t[idx]
                if em.any():
                    bce = F.binary_cross_entropy_with_logits(out["event_logits"][em], event_labels_t[idx][em], reduction="none")
                    loss = loss + float(cfg["AUX_BCE_WEIGHT"]) * (bce * weights_t[idx][em]).sum() / max(1, len(idx))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for {model_name}, seed {seed}, epoch {epoch + 1}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += float(loss.item()) * len(idx)
            seen += len(idx)
        score = validation_wis(model, bundle, val_idx, val_hmask, device)
        if not np.isfinite(score):
            raise FloatingPointError(f"Nonfinite validation WIS for {model_name}")
        curves.append({"epoch": epoch + 1, "train_loss": total / max(1, seen), "inner_val_scaled_wis": score})
        print(f"model={model_name} seed={seed} epoch={epoch + 1} inner_wis={score:.5f}", flush=True)
        if score < best - 1e-6:
            best, bad = score, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= int(cfg["PATIENCE"]):
                break
    if best_state is None:
        raise RuntimeError("No model checkpoint was selected")
    model.load_state_dict(best_state)
    info = {"model": model_name, "seed": int(seed), "head_type": head_type,
            "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "best_inner_val_scaled_wis": best, "epochs_ran": len(curves),
            "train_seconds": round(time.time() - start, 2), "model_kwargs": kwargs}
    return model, info, pd.DataFrame(curves)
