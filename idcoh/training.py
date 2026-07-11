"""Amortized posterior training for Phase C0.

L_obs = NLL of the true (M_t, z_t) under the model's posterior at each step of
each episode. Batched across (episode, step) pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from . import latent
from .data import EpisodeRecord
from .models import base as mb


@dataclass
class TrainBatch:
    """A minibatch of (episode, target-step) pairs, all padded to H_max."""
    action_feats: torch.Tensor       # [B, H_max, A]
    y_feats: torch.Tensor            # [B, H_max, Q]
    lengths: torch.Tensor            # [B]
    target_t: torch.Tensor           # [B]  step index for the loss
    target_class_idx: torch.Tensor   # [B]
    target_theta: List[torch.Tensor] # per-item [P_m_i]

    def to(self, device, dtype):
        self.action_feats = self.action_feats.to(device=device, dtype=dtype)
        self.y_feats = self.y_feats.to(device=device, dtype=dtype)
        self.target_theta = [t.to(device=device, dtype=dtype) for t in self.target_theta]
        return self


def make_examples(records: List[EpisodeRecord], y_dim: int, device, dtype):
    """Flatten records into a list of (episode_idx, target_t) example indices,
    plus per-episode tensors ready to slice for a batch."""
    per_ep = []
    examples = []
    for ei, rec in enumerate(records):
        T = len(rec.actions_taken)
        act = torch.zeros(T, mb.ACTION_DIM, device=device, dtype=dtype)
        ys = torch.zeros(T, y_dim, device=device, dtype=dtype)
        for i in range(T):
            act[i] = mb.encode_action(rec.actions_taken[i], device, dtype)
            y = rec.ys[i]
            n = min(y.numel(), y_dim)
            ys[i, :n] = mb.encode_y(y[:n].to(device=device, dtype=dtype))
        per_ep.append(dict(act=act, ys=ys, zs=[z.to(device=device, dtype=dtype)
                                               for z in rec.zs_true],
                           classes=[latent.MODEL_CLASSES.index(c)
                                    for c in rec.classes_true]))
        examples.extend([(ei, t) for t in range(T)])
    return per_ep, examples


def sample_batch(per_ep, examples, indices, y_dim, device, dtype,
                 h_max: int) -> TrainBatch:
    B = len(indices)
    act = torch.zeros(B, h_max, mb.ACTION_DIM, device=device, dtype=dtype)
    ys = torch.zeros(B, h_max, y_dim, device=device, dtype=dtype)
    lengths = torch.zeros(B, dtype=torch.long, device=device)
    target_t = torch.zeros(B, dtype=torch.long, device=device)
    target_class_idx = torch.zeros(B, dtype=torch.long, device=device)
    target_theta = []
    for k, idx in enumerate(indices):
        ei, t = examples[idx]
        rec = per_ep[ei]
        T = rec["act"].shape[0]
        L = min(t + 1, h_max)
        act[k, :L] = rec["act"][:L]
        ys[k, :L] = rec["ys"][:L]
        lengths[k] = L
        target_t[k] = L - 1
        target_class_idx[k] = rec["classes"][t]
        target_theta.append(rec["zs"][t])
    return TrainBatch(action_feats=act, y_feats=ys, lengths=lengths,
                      target_t=target_t, target_class_idx=target_class_idx,
                      target_theta=target_theta)


def train_model(model: mb.PosteriorModel, records: List[EpisodeRecord], *,
                y_dim: int, device, dtype, h_max: int,
                batch_size: int = 64, n_steps: int = 3000,
                lr: float = 1e-3, seed: int = 0, log_every: int = 500,
                val_records: Optional[List[EpisodeRecord]] = None,
                early_stop_patience: int = 0, eval_every: int = 250) -> dict:
    """Train `model` in-place. If `val_records` and `early_stop_patience>0`,
    train to a validation plateau: evaluate val NLL every `eval_every` steps,
    keep the best weights, stop after `patience` consecutive non-improvements.
    Returns final/best loss, val history, stop step."""
    per_ep, examples = make_examples(records, y_dim, device, dtype)
    val_per_ep = val_examples = None
    if val_records is not None:
        val_per_ep, val_examples = make_examples(val_records, y_dim, device, dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = optim.Adam(model.parameters(), lr=lr)
    history = []; val_history = []
    n = len(examples)
    best_val = float("inf"); best_state = None; bad = 0; stop_step = n_steps

    def _val_nll():
        idx = list(range(len(val_examples)))
        tot = 0.0; nb = 0
        for j in range(0, len(idx), batch_size):
            sub = idx[j:j + batch_size]
            b = sample_batch(val_per_ep, val_examples, sub, y_dim, device, dtype, h_max)
            with torch.no_grad():
                tot += float(_step_nll(model, b).item()); nb += 1
        return tot / max(1, nb)

    for step in range(n_steps):
        idx = torch.randint(0, n, (batch_size,), generator=gen).tolist()
        batch = sample_batch(per_ep, examples, idx, y_dim, device, dtype, h_max)
        loss = _step_nll(model, batch)
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % log_every == 0 or step == 0:
            history.append((step + 1, float(loss.item())))
        if val_examples is not None and early_stop_patience > 0 \
                and (step + 1) % eval_every == 0:
            v = _val_nll()
            val_history.append((step + 1, v))
            if v < best_val - 1e-4:
                best_val = v; bad = 0
                best_state = {k: t.detach().clone()
                              for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= early_stop_patience:
                    stop_step = step + 1
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"final_loss": float(loss.item()), "best_val_nll": best_val,
            "history": history, "val_history": val_history, "stop_step": stop_step}


def _gather_h_at_target(h_all: torch.Tensor, target_t: torch.Tensor) -> torch.Tensor:
    """h_all [B,T,H] -> h [B,H] gathered at each item's target_t."""
    idx = target_t.view(-1, 1, 1).expand(-1, 1, h_all.shape[-1])
    return h_all.gather(1, idx).squeeze(1)


def _per_class_theta_log_prob(model, m: str, h: torch.Tensor,
                              target_theta_list, target_class_idx, class_idx):
    """log p(z_true | h) via `model.theta_log_prob(m, z, h)`, only for items
    whose target class == class_idx. Returns dense [B] (0 elsewhere)."""
    mask = target_class_idx == class_idx
    B_all = target_class_idx.shape[0]
    out = torch.zeros(B_all, device=h.device, dtype=h.dtype)
    if not mask.any():
        return out, mask
    z = torch.stack([target_theta_list[i] for i in range(B_all) if bool(mask[i])])
    h_c = h[mask]
    lp = model.theta_log_prob(m, z, h_c)                   # [B_c]
    out[mask] = lp
    return out, mask


def _step_nll(model: mb.PosteriorModel, batch: TrainBatch) -> torch.Tensor:
    """Batched NLL of (M, z_true) at each item's target_t. One encoder forward
    per training step (not per item). For an ensemble, one forward per member."""
    from .models.ensemble import DeepEnsembleGaussian
    B = batch.action_feats.shape[0]

    def _one_backbone_nll(m_model):
        h_all = m_model.encoder(batch.action_feats, batch.y_feats, batch.lengths)
        h = _gather_h_at_target(h_all, batch.target_t)     # [B, H]
        logits = m_model.class_head.fc(h)                  # [B, K]
        cls_lp = torch.log_softmax(logits, dim=-1)
        cls_nll = -cls_lp.gather(1, batch.target_class_idx.view(-1, 1)).squeeze(-1)
        th_lp_total = torch.zeros(B, device=h.device, dtype=h.dtype)
        for c_idx, m in enumerate(latent.MODEL_CLASSES):
            lp, _ = _per_class_theta_log_prob(m_model, m, h, batch.target_theta,
                                              batch.target_class_idx, c_idx)
            th_lp_total = th_lp_total + lp
        return cls_nll - th_lp_total                       # [B]

    if isinstance(model, DeepEnsembleGaussian):
        # log-mean-exp mixture across members over the FULL (class+theta) log-prob
        member_lps = torch.stack([-_one_backbone_nll(m) for m in model.members],
                                 dim=0)                     # [K, B]
        lnK = torch.log(torch.tensor(float(len(model.members)),
                                     device=member_lps.device, dtype=member_lps.dtype))
        agg_lp = torch.logsumexp(member_lps, dim=0) - lnK
        return (-agg_lp).mean()
    return _one_backbone_nll(model).mean()
