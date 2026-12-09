"""GRACE-KT light path (Algorithm 2 + Eqs. (2)-(9)) and the gate/probit of Eqs. (8), (10).

Shapes: B batch, L window length, K candidates, d embedding dimension.
Position t predicts the response at t from interactions 1..t-1 (strictly causal).
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hyperbolic as hyp


def probit_prob(logit, v, coef: float, use_probit: bool = True):
    """Eq. (8): p = σ(ℓ / sqrt(1 + (π/8) v))."""
    return torch.sigmoid(probit_logit(logit, v, coef, use_probit))


def probit_logit(logit, v, coef: float, use_probit: bool = True):
    if not use_probit:
        return logit
    return logit / torch.sqrt(1.0 + coef * v)


def soft_gate(v, theta: float, temp: float):
    """Eq. (10): g = σ((v − θ)/temp)."""
    return torch.sigmoid((v - theta) / temp)


class GraceKT(nn.Module):
    def __init__(self, n_items: int, n_concepts: int, cand: torch.Tensor, cand_mask: torch.Tensor, mcfg):
        super().__init__()
        d = int(mcfg.d)
        self.d = d
        self.cfg = mcfg
        self.n_concepts = n_concepts
        self.register_buffer("cand", cand.long())          # [Nc, K]
        self.register_buffer("cand_mask", cand_mask.bool())  # [Nc, K]
        self.K = cand.shape[1]

        # concept geometry (Eq. (2)): tangent parameters v_c and learnable curvature κ
        self.v_c = nn.Parameter(torch.randn(n_concepts, d) * 0.05)
        c0 = float(mcfg.curvature_init)
        self.curv_raw = nn.Parameter(torch.tensor(math.log(math.expm1(c0))))  # c = softplus(raw)

        # depth maps (Eq. (3)): {τ_ret, rad, τ_fus} = softplus(a r̂ + b)
        self.a = nn.Parameter(torch.zeros(3))
        self.b = nn.Parameter(torch.full((3,), math.log(math.e - 1.0)))  # softplus(b) = 1 at init
        mask = torch.ones(3)
        for i, nm in enumerate(["ret", "rad", "fus"]):
            if nm in list(mcfg.freeze_slopes or []):
                mask[i] = 0.0
        self.register_buffer("slope_mask", mask)

        # history encoder u_t
        self.item_emb = nn.Embedding(n_items, d)
        self.resp_emb = nn.Embedding(2, d)
        self.enc_concept = nn.Linear(d, d)
        self.start = nn.Parameter(torch.zeros(d))
        self.encoder = nn.LSTM(d, d, batch_first=True)

        # asymmetric fusion (Eq. (5))
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(float(mcfg.dropout))
        self.ln = nn.LayerNorm(d)

        # distributional state (Eq. (6)); keys from [h; resp(r)], queries from h
        self.q_mu = nn.Linear(d, d)
        self.q_lv = nn.Linear(d, d)
        self.resp_k = nn.Embedding(3, d)  # 0/1 responses, 2 = "no previous response" (symmetric-keys ablation)
        self.k_mu = nn.Linear(2 * d, d)
        self.k_lv = nn.Linear(2 * d, d)

        # uncertainty-coupled forgetting (Eq. (9))
        g0 = float(mcfg.gamma0)
        if bool(mcfg.gamma0_learnable):
            self.gamma0 = nn.Parameter(torch.tensor(g0))
        else:
            self.register_buffer("gamma0", torch.tensor(g0))

        # heads (Eq. (8))
        self.state_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(float(mcfg.dropout)))
        self.var_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.light_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(float(mcfg.dropout)), nn.Linear(d, 1))

    # ------------------------------------------------------------------ geometry
    @property
    def curvature(self):
        return F.softplus(self.curv_raw) + 1e-4

    def concept_points(self):
        if self.cfg.geometry == "euclidean":
            return self.v_c
        return hyp.expmap0(self.v_c, self.curvature)

    def radial_depth(self, E=None):
        """r(c) = d_κ(o, e_c) and r̂(c) = r(c) / max r (Eq. (2))."""
        E = self.concept_points() if E is None else E
        r = E.norm(dim=-1) if self.cfg.geometry == "euclidean" else hyp.dist0(E, self.curvature)
        return r, r / r.max().clamp_min(1e-6)

    def _dist(self, x, y):
        if self.cfg.geometry == "euclidean":
            return (x - y).norm(dim=-1)
        return hyp.dist(x, y, self.curvature)

    def _log0(self, x):
        if self.cfg.geometry == "euclidean":
            return x
        return hyp.logmap0(x, self.curvature)

    def depth_params(self, rhat):
        a = self.a * self.slope_mask
        p = F.softplus(rhat.unsqueeze(-1) * a + self.b) + 1e-3
        return p[..., 0], p[..., 1], p[..., 2]  # τ_ret, rad, τ_fus

    # ------------------------------------------------------------------ Algorithm 2
    def retrieve(self, c_tgt, E, rhat):
        """Depth-conditioned retrieval weights (Eqs. (3)-(4)). Depends on the target concept only."""
        idx = self.cand[c_tgt]                # [..., K]
        valid = self.cand_mask[c_tgt]         # [..., K]
        e_t = E[c_tgt].unsqueeze(-2)          # [..., 1, d]
        e_j = E[idx]                          # [..., K, d]
        dj = self._dist(e_t.expand_as(e_j), e_j)  # [..., K]
        r_t = rhat[c_tgt]
        tau_ret, rad, tau_fus = self.depth_params(r_t)

        if self.cfg.retriever == "fixed_scope":
            # w/o DCR: fixed-scope retriever, depth-independent uniform weights over the candidate list
            logits = torch.zeros_like(dj)
            tau_fus = torch.ones_like(tau_fus)
        else:
            logits = -dj / tau_ret.unsqueeze(-1) + F.logsigmoid((rad.unsqueeze(-1) - dj) / float(self.cfg.gate_scale_s))

        # budget B(c) = B0 (1 − ρ r̂(c)); only binds when K > B(c)
        B = float(self.cfg.B0) * (1 - float(self.cfg.rho) * r_t) if self.cfg.budget == "depth" else torch.full_like(r_t, float(self.cfg.B0))
        if self.K > float(self.cfg.B0) * (1 - float(self.cfg.rho)) - 1e-9:
            dmask = dj.masked_fill(~valid, float("inf"))
            rank = dmask.argsort(-1).argsort(-1)
            valid = valid & (rank < torch.floor(B).unsqueeze(-1))
        logits = logits.masked_fill(~valid, float("-inf"))
        w = torch.softmax(logits, dim=-1)
        return idx, valid, w, tau_fus, (tau_ret, rad, tau_fus)

    def encode_history(self, q, r, z_c):
        x = self.item_emb(q) + self.resp_emb(r) + self.enc_concept(z_c)
        B = q.shape[0]
        x = torch.cat([self.start.expand(B, 1, -1), x[:, :-1]], dim=1)  # u_t sees interactions < t
        u, _ = self.encoder(x)
        return u

    def forward(self, batch: Dict[str, torch.Tensor], drop_mask=None) -> Dict[str, torch.Tensor]:
        q, c, r, t, valid = batch["q"], batch["c"], batch["r"], batch["t"], batch["valid"]
        if drop_mask is not None:  # contrastive view: dropped positions are removed from attention
            valid = valid & ~drop_mask
        B, L = q.shape
        d = self.d
        E = self.concept_points()                                  # [Nc, d]
        _, rhat = self.radial_depth(E)
        Ztan = self._log0(E)                                       # tangent images
        u = self.encode_history(q, r, Ztan[c])                     # [B, L, d]

        idx, cmask, w, tau_fus, dparams = self.retrieve(c, E, rhat)
        z = Ztan[idx]                                              # [B, L, K, d]
        Q = self.Wq(u)
        Kz = self.Wk(z)
        Vz = self.Wv(z)
        logw = torch.log(w.clamp_min(1e-12)).masked_fill(~cmask, float("-inf"))
        att = (Q.unsqueeze(-2) * Kz).sum(-1) / (math.sqrt(d) * tau_fus.unsqueeze(-1)) + logw
        alpha = torch.softmax(att, dim=-1)
        fused = self.Wo((alpha.unsqueeze(-1) * Vz).sum(-2))
        h = self.ln(self.drop(fused + Ztan[c] + self.Wq(self.item_emb(q))))   # Eq. (5)

        # ---------------- distributional state (Eq. (6))
        lo, hi = float(self.cfg.std_clip[0]), float(self.cfg.std_clip[1])
        rk = self.resp_k(r)
        kin = torch.cat([h, rk], -1)
        mu_k = self.k_mu(kin)
        sd_k = torch.exp(0.5 * self.k_lv(kin)).clamp(lo, hi)
        if self.cfg.symmetric_keys:
            r_prev = torch.cat([torch.full_like(r[:, :1], 2), r[:, :-1]], 1)
            qin = torch.cat([h, self.resp_k(r_prev)], -1)
            mu_u = self.k_mu(qin)
            sd_u = torch.exp(0.5 * self.k_lv(qin)).clamp(lo, hi)
        else:
            mu_u = self.q_mu(h)
            sd_u = torch.exp(0.5 * self.q_lv(h)).clamp(lo, hi)
        if self.cfg.state == "point":
            sd_u = torch.zeros_like(sd_u)
            sd_k = torch.zeros_like(sd_k)

        # ---------------- temporal attention: −W2² (Eq. (7)) + coupled forgetting bias (Eq. (9))
        if self.cfg.kernel == "dot":
            score = torch.einsum("bid,bjd->bij", mu_u, mu_k) / math.sqrt(d)
        else:
            dm = (mu_u.unsqueeze(2) - mu_k.unsqueeze(1)).pow(2).sum(-1)
            ds = (sd_u.unsqueeze(2) - sd_k.unsqueeze(1)).pow(2).sum(-1)
            score = -(dm + ds) / math.sqrt(d)
        vf = valid.float()
        var_pos = sd_u.pow(2).mean(-1) * vf                                    # (1/d) Σ_k σ²_{u,i,k}
        sbar = (var_pos.cumsum(1) / vf.cumsum(1).clamp_min(1.0)).detach()       # running sequence variance, detached
        gamma = F.softplus(self.gamma0) * (1.0 + float(self.cfg.lambda_couple) * sbar)  # [B, L]
        dt = (t.unsqueeze(2) - t.unsqueeze(1)).clamp_min(0.0)                 # Δt_tj = (τ_t − τ_j)+
        bias = -gamma.unsqueeze(-1) * torch.log1p(dt)
        logits = score + bias
        causal = torch.ones(L, L, dtype=torch.bool, device=q.device).tril(-1)   # strictly causal: j < t
        amask = causal.unsqueeze(0) & valid.unsqueeze(1)
        logits = logits.masked_fill(~amask, float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0) * amask.any(-1, keepdim=True).float()
        ctx_mu = attn @ mu_k
        ctx_var = attn @ sd_k.pow(2)

        # ---------------- heads (Eq. (8))
        state = self.state_head(torch.cat([mu_u, ctx_mu], -1))
        if self.cfg.state == "point":
            v = F.softplus(self.var_head(torch.cat([mu_u, ctx_mu], -1))).squeeze(-1)
        else:
            v = F.softplus(self.var_head(torch.cat([sd_u.pow(2), ctx_var], -1))).squeeze(-1)
        logit_light = self.light_head(state).squeeze(-1)

        ent = -(w.clamp_min(1e-12).log() * w).masked_fill(~cmask, 0.0).sum(-1)
        return {
            "logit_light": logit_light, "v": v, "mu_u": mu_u, "sd_u": sd_u, "sbar": sbar, "gamma": gamma,
            "w_ret": w, "cand_idx": idx, "cand_valid": cmask, "neff": ent.exp(), "rhat": rhat[c],
            "tau_ret": dparams[0], "rad": dparams[1], "tau_fus": dparams[2],
        }

    # ------------------------------------------------------------------ parameter groups
    def curvature_params(self):
        return [self.curv_raw]

    def hyperbolic_params(self):
        return [self.curv_raw, self.v_c, self.a, self.b]
