# nets.py -- MQHG-Net model.

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, din: int, dout: int, hidden: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        hidden = max(dout, din * 2) if hidden is None else hidden
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dout))

    def forward(self, x):
        return self.net(x)


class AttnPool(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.scorer = nn.Linear(d_model, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        s = torch.tanh(self.proj(x))
        logits = self.scorer(s).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        a = torch.softmax(logits, dim=1)
        a = self.drop(a)
        return torch.sum(x * a.unsqueeze(-1), dim=1), a


class HypergraphLayer(nn.Module):
    """Behaviourally identical to the published layer."""

    def __init__(self, d_model: int, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.roi_to_q = nn.Linear(d_model, d_model, bias=False)
        self.mod_to_q = nn.Linear(d_model, d_model, bias=False)
        self.q_to_roi = nn.Linear(d_model, d_model, bias=False)
        self.q_to_mod = nn.Linear(d_model, d_model, bias=False)
        self.ln_E, self.ln_T, self.ln_U = (nn.LayerNorm(d_model) for _ in range(3))
        self.ffn_E = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))
        self.ffn_T = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))
        self.ffn_U = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))

    def forward(self, T, U, E, H, G):
        msg_E = (torch.einsum("bkr,brd->bkd", H.transpose(1, 2), self.roi_to_q(T))
                 + torch.einsum("bkm,bmd->bkd", G.transpose(1, 2), self.mod_to_q(U)))
        E = self.ln_E(E + self.drop(F.gelu(msg_E)))
        E = self.ln_E(E + self.drop(self.ffn_E(E)))

        msg_T = torch.einsum("brk,bkd->brd", H, self.q_to_roi(E))
        T = self.ln_T(T + self.drop(F.gelu(msg_T)))
        T = self.ln_T(T + self.drop(self.ffn_T(T)))

        msg_U = torch.einsum("bmk,bkd->bmd", G, self.q_to_mod(E))
        U = self.ln_U(U + self.drop(F.gelu(msg_U)))
        U = self.ln_U(U + self.drop(self.ffn_U(U)))
        return T, U, E


@dataclass
class Cfg:
    n_roi: int = 68
    n_query: int = 16
    d_model: int = 128
    n_hg_layers: int = 1
    ffn_mult: int = 4
    dropout: float = 0.1
    d_plasma_in: int = 4
    d_apoe_in: int = 1
    d_demo_in: int = 3
    n_mod: int = 3


class _ROIEncoder(nn.Module):
    """Per-ROI affine embedding of the scalar MRI feature."""

    def __init__(self, cfg: Cfg):
        super().__init__()
        self.roi_w = nn.Parameter(torch.randn(cfg.n_roi, cfg.d_model) * 0.02)
        self.roi_b = nn.Parameter(torch.zeros(cfg.n_roi, cfg.d_model))

    def forward(self, x_mri):
        return x_mri.unsqueeze(-1) * self.roi_w.unsqueeze(0) + self.roi_b.unsqueeze(0)


class _ModEncoder(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.plasma_mlp = MLP(cfg.d_plasma_in, cfg.d_model, dropout=cfg.dropout)
        self.apoe_mlp = MLP(cfg.d_apoe_in, cfg.d_model, dropout=cfg.dropout)
        self.demo_mlp = MLP(cfg.d_demo_in, cfg.d_model, dropout=cfg.dropout)

    def forward(self, x_plasma, x_apoe, x_demo):
        return torch.stack([self.plasma_mlp(x_plasma), self.apoe_mlp(x_apoe),
                            self.demo_mlp(x_demo)], dim=1)


class _Heads(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.tauG = nn.Linear(cfg.d_model, 1)
        self.amy = nn.Linear(cfg.d_model, 1)
        self.roi = nn.Linear(cfg.d_model, 1)


def _avail_stack(avail_plasma, avail_apoe, avail_demo, ref):
    if avail_plasma is not None and avail_apoe is not None and avail_demo is not None:
        return torch.stack([avail_plasma, avail_apoe, avail_demo], dim=1).to(ref.dtype)
    return None


class HypergraphNet(nn.Module):
    """MQHG-Net model."""

    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.roi_enc = _ROIEncoder(cfg)
        self.mod_enc = _ModEncoder(cfg)
        self.K = cfg.n_query

        self.E0 = nn.Parameter(torch.randn(self.K, D) * 0.02)
        self.hg_layers = nn.ModuleList([HypergraphLayer(D, cfg.ffn_mult, cfg.dropout)
                                        for _ in range(cfg.n_hg_layers)])
        self.pool = AttnPool(D, cfg.dropout)
        self.heads = _Heads(cfg)

        self.Qproto = nn.Parameter(torch.randn(self.K, D))
        self.qproj = nn.Linear(D, D, bias=False)
        self.mod2K = nn.Linear(D, self.K)
        self.log_scale = nn.Parameter(torch.tensor(2.5))

    def _learned_incidence_sharp(self, T, U, avail):
        Tn = F.normalize(self.qproj(T), dim=-1)
        Qn = F.normalize(self.Qproto, dim=-1)
        scale = torch.exp(self.log_scale)
        logits = torch.einsum("brd,kd->brk", Tn, Qn) * scale
        H = torch.softmax(logits, dim=-1)
        G = torch.softmax(self.mod2K(U), dim=-1)
        if avail is not None:
            G = G * avail.unsqueeze(-1)
        return H, G

    def forward(self, x_mri, x_plasma, x_apoe, x_demo,
                avail_plasma=None, avail_apoe=None, avail_demo=None, return_attn=False):
        B = x_mri.size(0)
        T = self.roi_enc(x_mri)
        U = self.mod_enc(x_plasma, x_apoe, x_demo)
        avail = _avail_stack(avail_plasma, avail_apoe, avail_demo, U)
        H, G = self._learned_incidence_sharp(T, U, avail)

        E = self.E0.unsqueeze(0).expand(B, -1, -1)
        for layer in self.hg_layers:
            T, U, E = layer(T, U, E, H, G)
        h, pool_attn = self.pool(E)

        out = {
            "tau_global_logit": self.heads.tauG(h).squeeze(-1),
            "amy_logit": self.heads.amy(h).squeeze(-1),
            "tau_roi_logits": self.heads.roi(T).squeeze(-1),
        }
        if return_attn:
            out.update({"H_roi_to_query": H, "G_mod_to_query": G, "pool_attn": pool_attn,
                        "T_roi": T, "U_mod": U, "E_query": E})
        return out
