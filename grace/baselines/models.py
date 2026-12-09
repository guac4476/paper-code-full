"""The 21 baselines of the GRACE-KT paper (Section 4.1), on the same data, splits and windows as GRACE-KT.

Convention (identical to GRACE-KT): batch tensors are [B, L]; the model returns prob[:, t] = P(r_t = 1)
computed from interactions < t plus the item/concept of position t. Position 0 of a window has no history
and is never scored for baselines.

Fidelity tiers (see BASELINES.md):
  A  official code vendored unchanged from pyKT (MIT): DKT, SAKT, AKT, simpleKT, UKT
  B  re-implemented from the full paper (open access):  ELAKT, QmatrixKT (QAKT), TGMN, BKT, 3S-BKT
  C  re-implemented from the abstract / partial description (paper paywalled, no code): L-HAKT, MFFA-DKT,
     XKT, OPKT, MetaPath-KT, AttnPretrain-KT, SubjMap-KT
  D  only title + keywords + the GRACE-KT paper's description available: BDGKT, Cluster-KT, CogSchema-KT,
     DualDomain-KT
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

from .. import hyperbolic as hyp
from .pykt_models.akt import AKT as _AKT, Architecture as _AKTArch
from .pykt_models.dkt import DKT as _DKT
from .pykt_models.sakt import SAKT as _SAKT
from .pykt_models.simplekt import simpleKT as _simpleKT
from .pykt_models.ukt import UKT as _UKT


def _shift_prob(p_next, B, L, device):
    """p_next[:, j] predicts position j+1 -> place into [B, L] (position 0 = 0.5, never scored)."""
    out = torch.full((B, L), 0.5, device=device)
    out[:, 1:] = p_next
    return out


def causal_mask(L, device, strict=True):
    return torch.ones(L, L, dtype=torch.bool, device=device).triu(0 if strict else 1)  # True = masked


def time_bucket(t):
    """log2 bucket of elapsed minutes between consecutive interactions (0..20)."""
    dt = torch.cat([torch.zeros_like(t[:, :1]), (t[:, 1:] - t[:, :-1]).clamp_min(0)], 1)
    return torch.log2(1 + dt).floor().clamp(0, 20).long()


class Base(nn.Module):
    tier = "?"
    needs_pretrain = False

    def __init__(self, info: Dict, hp: Dict):
        super().__init__()
        self.info, self.hp = info, hp
        self.Nc, self.Nq, self.L = info["n_concepts"], info["n_items"], info["L"]

    def pretrain(self, flat, data, device):  # optional stage
        pass


# =============================================================================== Tier A: pyKT
class DKT(Base):
    tier = "A"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        self.m = _DKT(self.Nc, int(hp["emb_size"]), float(hp["dropout"]))

    def forward(self, b):
        c, r = b["c"], b["r"]
        y = self.m(c, r)                                            # [B, L, Nc]
        p = torch.gather(y[:, :-1], 2, c[:, 1:].unsqueeze(-1)).squeeze(-1)
        return {"prob": _shift_prob(p, *c.shape, c.device)}


class SAKT(Base):
    tier = "A"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        self.m = _SAKT(self.Nc, self.L, int(hp["emb_size"]), int(hp["num_attn_heads"]), float(hp["dropout"]), int(hp.get("num_en", 1)))

    def forward(self, b):
        c, r = b["c"], b["r"]
        p = self.m(c[:, :-1], r[:, :-1], c[:, 1:])
        return {"prob": _shift_prob(p, *c.shape, c.device)}


class AKT(Base):
    tier = "A"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        self.m = _AKT(self.Nc, self.Nq, int(hp["d_model"]), int(hp["n_blocks"]), float(hp["dropout"]), d_ff=int(hp["d_ff"]))

    def forward(self, b):
        p, reg = self.m(b["c"], b["r"], b["q"])
        p = p.clone()
        p[:, 0] = 0.5
        return {"prob": p, "aux": reg}


def _dcur(b, aug=None):
    q, c, r = b["q"], b["c"], b["r"]
    d = {"qseqs": q[:, :-1], "cseqs": c[:, :-1], "rseqs": r[:, :-1], "shft_qseqs": q[:, 1:], "shft_cseqs": c[:, 1:],
         "shft_rseqs": r[:, 1:], "masks": b["valid"][:, 1:], "smasks": (b["valid"] & b["score"])[:, 1:]}
    if aug is not None:
        d["r_aug"], d["shft_r_aug"] = aug[:, :-1], aug[:, 1:]
    return d


class SimpleKT(Base):
    tier = "A"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        self.m = _simpleKT(self.Nc, self.Nq, int(hp["d_model"]), int(hp["n_blocks"]), float(hp["dropout"]),
                           d_ff=int(hp["d_ff"]), seq_len=self.L, final_fc_dim=int(hp.get("final_fc_dim", 512)),
                           num_attn_heads=int(hp.get("num_attn_heads", 8)))

    def forward(self, b):
        y = self.m(_dcur(b), train=True)[0]
        p = y.clone()
        p[:, 0] = 0.5
        return {"prob": p}


class UKT(Base):
    """Official UKT (stochastic embeddings + Wasserstein attention + uncertainty-aware CL).
    The CL augmentation r_aug flips responses with probability hp['aug_p'] (aleatory-uncertainty augmentation)."""
    tier = "A"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        self.use_cl = int(hp.get("use_CL", 1))
        self.m = _UKT(self.Nc, self.Nq, int(hp["d_model"]), int(hp["n_blocks"]), float(hp["dropout"]), d_ff=int(hp["d_ff"]),
                      seq_len=self.L, num_attn_heads=int(hp.get("num_attn_heads", 8)), use_CL=bool(self.use_cl),
                      cl_weight=float(hp.get("cl_weight", 0.02)), final_fc_dim=int(hp.get("final_fc_dim", 256)),
                      final_fc_dim2=int(hp.get("final_fc_dim2", 256)), emb_type="stoc_qid", atten_type="w2")
        self.d = int(hp["d_model"])

    def forward(self, b):
        if self.training and self.use_cl:
            flip = (torch.rand_like(b["r"].float()) < float(self.hp.get("aug_p", 0.1))) & b["valid"]
            aug = torch.where(flip, 1 - b["r"], b["r"])
            y, cl, _, _, _ = self.m(_dcur(b, aug), train=True)
            p = y.clone()
            p[:, 0] = 0.5
            return {"prob": p, "aux": self.m.cl_weight * cl}
        y, concat_q = self.m(_dcur(b), qtest=True)
        cov = concat_q[..., self.d:2 * self.d]
        p = y.clone()
        p[:, 0] = 0.5
        return {"prob": p, "unc": (F.elu(cov) + 1).mean(-1)}  # predictive variance proxy of UKT's covariance


# =============================================================================== shared blocks
class CausalEncoder(nn.Module):
    """Pre-LN transformer block(s) with a causal mask (strict: position t sees < t)."""

    def __init__(self, d, heads, layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleDict({
            "att": nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True),
            "ln1": nn.LayerNorm(d), "ln2": nn.LayerNorm(d),
            "ff": nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * d, d)),
            "drop": nn.Dropout(dropout)}) for _ in range(layers)])

    def forward(self, q, k, v, strict=True):
        L = q.shape[1]
        mask = causal_mask(L, q.device, strict)
        if strict:
            mask = mask.clone()
            mask[0, 0] = False  # avoid empty row; position 0 is never scored
        h = q
        for ly in self.layers:
            a, _ = ly["att"](ly["ln1"](h), ly["ln1"](k), ly["ln1"](v), attn_mask=mask, need_weights=False)
            h = h + ly["drop"](a)
            h = h + ly["drop"](ly["ff"](ly["ln2"](h)))
        return h


def mlp_out(din, d, dropout):
    return nn.Sequential(nn.Linear(din, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))


def norm_adj(Nc, edges, device=None, self_loop=True):
    A = torch.zeros(Nc, Nc)
    if len(edges):
        e = torch.as_tensor(np.asarray(edges), dtype=torch.long)
        A[e[:, 0], e[:, 1]] = 1
        A[e[:, 1], e[:, 0]] = 1
    if self_loop:
        A = A + torch.eye(Nc)
    dinv = A.sum(1).clamp_min(1).pow(-0.5)
    return dinv[:, None] * A * dinv[None]


# =============================================================================== Tier B
class ELAKT(Base):
    """ELAKT (Pu et al., TOIS 2024): knowledge aggregation (KAENC encoder, or causal conv KACC when n>0), causal
    encoder, locality smoothing with a causal convolution of kernel e, per-KC output, multi-step correction loss."""
    tier = "B"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d, h, dr = int(hp["d_model"]), int(hp["heads"]), float(hp["dropout"])
        self.qe = nn.Embedding(self.Nc, d)
        self.ke = nn.Embedding(2 * self.Nc, d)
        self.n, self.e = int(hp["n"]), int(hp["e"])
        if self.n > 0:
            self.kacc = nn.Conv1d(d, d, self.n)
        else:
            self.kaenc = CausalEncoder(d, h, 1, dr)
        self.enc = CausalEncoder(d, h, 1, dr)
        self.smooth = nn.Conv1d(d, d, self.e)
        self.out = nn.Linear(d, self.Nc)
        self.u, self.beta = int(hp.get("u", 2)), float(hp.get("beta", 0.5))

    def forward(self, b):
        c, r = b["c"], b["r"]
        q = self.qe(c)
        kv = self.ke(c + self.Nc * r)
        if self.n > 0:
            kv = self.kacc(F.pad(kv.transpose(1, 2), (self.n - 1, 0))).transpose(1, 2)
        else:
            kv = self.kaenc(q, kv, kv, strict=False)
        h = self.enc(q, kv, kv, strict=False)          # state after observing interaction t (includes r_t)
        cs = self.smooth(F.pad(h.transpose(1, 2), (self.e - 1, 0))).transpose(1, 2)
        s = self.out(cs)                               # [B, L, Nc] logits of every KC
        logit_next = torch.gather(s[:, :-1], 2, c[:, 1:].unsqueeze(-1)).squeeze(-1)
        out = {"prob": _shift_prob(torch.sigmoid(logit_next), *c.shape, c.device)}
        if self.training and self.u > 1:  # prediction-correction: state at t also predicts t+2..t+u (weights β^(i-1) relative to t+1)
            aux = 0.0
            m = b["valid"] & b["score"]
            for i in range(2, self.u + 1):
                lg = torch.gather(s[:, :-i], 2, c[:, i:].unsqueeze(-1)).squeeze(-1)
                mm = m[:, i:]
                if mm.any():
                    aux = aux + self.beta ** (i - 1) * F.binary_cross_entropy_with_logits(lg[mm], r[:, i:][mm].float())
            out["aux"] = aux
        return out


class QAKT(Base):
    """QmatrixKT / QAKT (Jia et al., Applied Intelligence 2026; arXiv 2304.08168): learned soft Q-matrix
    P = σ(W_p), hybrid Rasch embedding, AKT monotonic attention (pyKT Architecture), two-phase training."""
    tier = "B"
    needs_pretrain = True

    def __init__(self, info, hp):
        super().__init__(info, hp)
        D = int(hp["d_model"])
        self.D = D
        self.Wp = nn.Parameter(torch.randn(self.Nc, self.Nq) * 0.1)
        if bool(hp.get("init_from_tags", False)):  # optional prior (off by default: QAKT learns P from responses)
            i2c = torch.as_tensor(info["item2concept"])
            with torch.no_grad():
                self.Wp[i2c, torch.arange(self.Nq)] = 2.0
        self.register_buffer("Pfixed", torch.zeros(0))
        self.E = nn.Linear(self.Nc, D)
        self.mu = nn.Embedding(self.Nq, 1)
        nn.init.zeros_(self.mu.weight)
        self.ln_x, self.ln_y = nn.LayerNorm(D), nn.LayerNorm(2 * D)
        self.y_proj = nn.Linear(2 * D, D)
        self.arch = _AKTArch(n_question=self.Nc, n_blocks=int(hp["n_blocks"]), n_heads=8, dropout=float(hp["dropout"]),
                             d_model=D, d_feature=D / 8, d_ff=int(hp["d_ff"]), kq_same=1, model_type="akt", emb_type="qid")
        self.out = nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, 512), nn.ReLU(), nn.Dropout(float(hp["dropout"])),
                                 nn.LayerNorm(512), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(float(hp["dropout"])),
                                 nn.LayerNorm(256), nn.Linear(256, 1))
        self.drop = nn.Dropout(0.05)
        self.phase = 1

    def Q(self):
        return self.Pfixed if self.Pfixed.numel() else torch.sigmoid(self.Wp)

    def _k(self, cq):
        return F.relu(self.E(self.drop(cq))) / cq.sum(-1, keepdim=True).clamp_min(1e-6)

    def forward(self, b):
        q, r = b["q"], b["r"]
        P = self.Q()                                   # [Nc, Nq]
        cq = P.t()[q]                                  # [B, L, Nc]
        mu = self.mu(q)
        x = self.ln_x(self._k(cq) + mu)
        pos = cq * r.unsqueeze(-1).float()
        neg = cq * (1 - r).unsqueeze(-1).float()
        kp = torch.where(r.unsqueeze(-1) == 1, self._k(pos), torch.zeros_like(x))
        kn = torch.where(r.unsqueeze(-1) == 0, self._k(neg), torch.zeros_like(x))
        y = self.y_proj(self.ln_y(torch.cat([kp, kn], -1) + mu))
        h = self.arch(x, y, mu)
        p = torch.sigmoid(self.out(torch.cat([h, x], -1)).squeeze(-1)).clone()
        p[:, 0] = 0.5
        aux = 1e-5 * (self.mu.weight ** 2).sum()
        if self.phase == 1 and not self.Pfixed.numel():
            c = torch.sigmoid(self.Wp)
            aux = aux + float(self.hp.get("beta_s", 1.0)) * (0.5 - (c - 0.5).abs()).sum() / self.Nq  # Σ(0.5−|c−0.5|), per question
        return {"prob": p, "aux": aux}

    def binarize(self, eta=0.99):
        with torch.no_grad():
            P = torch.sigmoid(self.Wp)
            Pb = (P >= eta * P.max(0, keepdim=True).values).float()  # keep, per question, the skills near its maximum
            self.Pfixed = Pb
        self.phase = 2


class TGMN(Base):
    """TGMN (Gad et al., KAIS 2026; arXiv 2410.01836): key-value memory with one slot per KC, keys pretrained with a
    hop-distance objective on the KC graph, dynamic adjacency A_t = softmax(Q_t K^T/√d) binarised at its first
    quartile, GCN over the value memory, short-term GRU over the last S interactions, erase/add write with
    status embedding, forgetting decay (1-γ)^(1-w)."""
    tier = "B"
    needs_pretrain = True

    def __init__(self, info, hp):
        super().__init__(info, hp)
        dk = dv = int(hp["d"])
        self.dk, self.S, self.gamma, self.tau = dk, int(hp.get("S", 10)), float(hp.get("gamma", 0.02)), float(hp.get("tau", 1.0))
        self.Mk = nn.Parameter(torch.randn(self.Nc, dk) * 0.1)
        self.Mv0 = nn.Parameter(torch.zeros(self.Nc, dv))
        self.qkey = nn.Embedding(self.Nq, dk)
        self.Wq = nn.Linear(dv, dk)
        self.gcn = nn.Linear(dv, dv)
        self.read = nn.Linear(self.Nc * dv, dv)
        self.ans = nn.Embedding(2 * self.Nq, dv)
        self.gru = nn.GRUCell(dv, dv)
        self.pred = nn.Linear(2 * dv, 1)
        self.status = nn.Embedding(4, 2 * dv)
        self.We, self.Wz = nn.Linear(2 * dv, dv), nn.Linear(2 * dv, dv)
        self.register_buffer("i2c", torch.as_tensor(info["item2concept"]).long())
        self.edges = info["edges"]

    def pretrain(self, flat, data, device):
        """Self-supervised hop-distance regression for the static keys (Dijkstra ground truth on the KC graph)."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path
        Nc = self.Nc
        e = np.asarray(self.edges).reshape(-1, 2)
        G = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(Nc, Nc)) if len(e) else csr_matrix((Nc, Nc))
        Dm = shortest_path(G, directed=False, unweighted=True)
        Dm[np.isinf(Dm)] = Dm[~np.isinf(Dm)].max() + 1 if np.isfinite(Dm).any() else 1
        Dt = torch.as_tensor(Dm / max(Dm.max(), 1), dtype=torch.float32, device=device)
        opt = torch.optim.Adam([self.Mk], lr=1e-2)
        for _ in range(300):
            d = torch.cdist(self.Mk, self.Mk)
            loss = F.mse_loss(d / d.max().clamp_min(1e-6), Dt)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():  # question keys initialised from their KC keys
            self.qkey.weight.copy_(self.Mk[self.i2c])
        self.Mk.requires_grad_(False)   # static keys stay fixed during tracking
        self.qkey.weight.requires_grad_(False)

    def forward(self, b):
        q, r, valid = b["q"], b["r"], b["valid"]
        B, L = q.shape
        Mv = self.Mv0.unsqueeze(0).expand(B, -1, -1).contiguous()
        h = torch.zeros(B, self.Mv0.shape[1], device=q.device)
        probs = [torch.full((B,), 0.5, device=q.device)]
        past = []
        kq_all = self.qkey(q)
        for t in range(L - 1):
            # ---- write interaction t (its response is now observed)
            kq = kq_all[:, t]
            w = torch.softmax(kq @ self.Mk.t() / self.tau, -1)                   # [B, Nc]
            m_t = self._ctx(Mv, w, h)
            pred_t = (probs[-1] > 0.5).long()
            u = self.status(pred_t * 2 + r[:, t]) + m_t
            e, z = torch.sigmoid(self.We(u)), torch.tanh(self.Wz(u))
            Mv_new = Mv * (1 - w.unsqueeze(-1) * e.unsqueeze(1)) + w.unsqueeze(-1) * z.unsqueeze(1)
            Mv_new = Mv_new * (1 - self.gamma) ** (1 - w).unsqueeze(-1)
            vt = valid[:, t].view(B, 1, 1).float()
            Mv = vt * Mv_new + (1 - vt) * Mv
            # short-term context over the last S interactions (relevancy to the next question)
            past.append(self.ans(q[:, t] + self.Nq * r[:, t]))
            P = torch.stack(past[-self.S:], 1)                                    # [B, S, dv]
            kn = kq_all[:, t + 1]
            ks = torch.stack([kq_all[:, j] for j in range(max(0, t + 1 - self.S), t + 1)], 1)
            o = torch.softmax((ks * kn.unsqueeze(1)).sum(-1) / math.sqrt(self.dk), -1)
            h = torch.where(valid[:, t:t + 1], self.gru((o.unsqueeze(-1) * P).sum(1), h), h)
            # ---- predict interaction t+1
            w1 = torch.softmax(kn @ self.Mk.t() / self.tau, -1)
            m1 = self._ctx(Mv, w1, h)
            probs.append(torch.sigmoid(self.pred(m1)).squeeze(-1))
        return {"prob": torch.stack(probs, 1)}

    def _ctx(self, Mv, w, h):
        # activation checkpointing: the B×Nc×Nc adjacency is recomputed in backward instead of being stored
        if self.training and torch.is_grad_enabled():
            return _ckpt(self._context, Mv, w, h, use_reentrant=False)
        return self._context(Mv, w, h)

    def _context(self, Mv, w, h):
        B = Mv.shape[0]
        A = torch.softmax(self.Wq(Mv) @ self.Mk.t() / math.sqrt(self.dk), -1)   # dynamic adjacency
        with torch.no_grad():
            thr = torch.quantile(A.reshape(B, -1).float(), 0.25, dim=1).view(B, 1, 1)
        Ab = (A >= thr).float() + torch.eye(self.Nc, device=A.device)
        dinv = Ab.sum(-1).clamp_min(1).pow(-0.5)
        An = dinv.unsqueeze(-1) * Ab * dinv.unsqueeze(1)
        H = F.relu(An @ self.gcn(w.unsqueeze(-1) * Mv))
        rt = torch.tanh(self.read(H.reshape(B, -1)))
        return torch.cat([rt, h], -1)


# =============================================================================== Tier C
def _adj_mask(Nc, edges, directed=False):
    A = torch.zeros(Nc, Nc, dtype=torch.bool)
    e = np.asarray(edges).reshape(-1, 2)
    if len(e):
        A[e[:, 1], e[:, 0]] = True          # row = receiver, column = sender
        if not directed:
            A[e[:, 0], e[:, 1]] = True
    return A


def poincare_pdist(x, c):
    """Pairwise Poincaré distance: arcosh(1 + 2c‖x−y‖² / ((1−c‖x‖²)(1−c‖y‖²))) / √c."""
    x2 = (x * x).sum(-1)
    d2 = torch.cdist(x, x).pow(2)
    den = (1 - c * x2).clamp_min(1e-5)
    arg = 1 + 2 * c * d2 / (den.unsqueeze(1) * den.unsqueeze(0))
    return torch.acosh(arg.clamp_min(1 + 1e-6)) / c.sqrt()


class LHAKT(Base):
    """L-HAKT (Fu et al., AAAI 2026) — reduced re-implementation. The LLM teacher/student agents operate on question
    texts/images that these benchmarks do not provide; the hierarchy they would extract is replaced by the dataset's
    concept hierarchy, and the agent-built graph by that hierarchy graph (relations: parent→child, child→parent);
    the 'real' graph is the co-occurrence graph. Kept: relation-aware multi-head hyperbolic graph attention
    (attention logits from the Poincaré distance, aggregation in the tangent space at the origin via log₀/exp₀),
    separate learnable curvatures for the two graphs, hyperbolic contrastive alignment between the two graph
    embeddings, a GRU in the tangent space with a difficulty context, and L = L_KT + α L_con."""
    tier = "C"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d = int(hp["d"])
        self.d, self.heads = d, int(hp.get("heads", 4))
        self.ce = nn.Parameter(torch.randn(self.Nc, d) * 0.05)
        self.qe = nn.Embedding(self.Nq, d)
        self.k_real, self.k_syn = nn.Parameter(torch.tensor(0.5413)), nn.Parameter(torch.tensor(0.5413))
        self.register_buffer("R_real", _adj_mask(self.Nc, info["cooc_edges"]).unsqueeze(0))
        de = info["directed_edges"]
        self.register_buffer("R_syn", torch.stack([_adj_mask(self.Nc, de, True), _adj_mask(self.Nc, np.asarray(de).reshape(-1, 2)[:, ::-1], True)]))
        self.W_real = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(1)])
        self.W_syn = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.self_real, self.self_syn = nn.Linear(d, d), nn.Linear(d, d)
        self.temp = nn.Parameter(torch.ones(self.heads))
        self.register_buffer("lvl", torch.as_tensor(info["level"], dtype=torch.float32))
        self.register_buffer("diff", torch.as_tensor(info["item_difficulty"], dtype=torch.float32))
        self.inp = nn.Linear(2 * d + 1, d)
        self.dctx = nn.Linear(2, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.out = mlp_out(2 * d, d, float(hp["dropout"]))
        self.alpha = float(hp["alpha"])

    def _hgat(self, R, Ws, Wself, k):
        c = F.softplus(k) + 1e-3
        x = hyp.expmap0(self.ce, c)                            # points on the Poincaré ball
        u = hyp.logmap0(x, c)                                  # tangent space at the origin
        D = poincare_pdist(x, c)                               # [Nc, Nc]
        hd = self.d // self.heads
        msg = Wself(u)
        for ri, W in enumerate(Ws):
            mask = R[ri]
            v = W(u).view(self.Nc, self.heads, hd)
            logits = -D.unsqueeze(0) / F.softplus(self.temp).view(-1, 1, 1)        # [H, Nc, Nc]
            logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
            att = torch.nan_to_num(torch.softmax(logits, -1), nan=0.0)
            msg = msg + torch.einsum("hij,jhd->ihd", att, v).reshape(self.Nc, self.d)
        z = hyp.expmap0(torch.tanh(msg), c)                     # back onto the ball
        return z, c

    def forward(self, b):
        q, c, r = b["q"], b["c"], b["r"]
        zr_h, cr = self._hgat(self.R_real, self.W_real, self.self_real, self.k_real)
        zs_h, cs = self._hgat(self.R_syn, self.W_syn, self.self_syn, self.k_syn)
        zr, zs = hyp.logmap0(zr_h, cr), hyp.logmap0(zs_h, cs)   # sequence module works in the tangent space
        zc = 0.5 * (zr + zs)
        xq = zc[c] + self.qe(q)
        x = self.inp(torch.cat([xq, zc[c], r.unsqueeze(-1).float()], -1))
        dc = self.dctx(torch.stack([self.diff[q], self.lvl[c] / self.lvl.max()], -1))
        hseq, _ = self.gru(x + dc)
        hprev = torch.cat([torch.zeros_like(hseq[:, :1]), hseq[:, :-1]], 1)
        p = torch.sigmoid(self.out(torch.cat([hprev, xq + dc], -1)).squeeze(-1)).clone()
        p[:, 0] = 0.5
        aux = 0.0
        if self.training and self.alpha > 0:  # contrastive alignment: same concept in both graphs = positive
            a, bb = F.normalize(zr, dim=-1), F.normalize(zs, dim=-1)
            aux = self.alpha * F.cross_entropy(a @ bb.t() / 0.1, torch.arange(self.Nc, device=a.device))
        return {"prob": p, "aux": aux}


class MFFADKT(Base):
    """MFFA-DKT (Liu et al., IEEE Access 2020): DKT whose input fuses several interaction features with an attention
    mechanism. Features available on every benchmark: concept, item, response, elapsed-time bucket, attempt count."""
    tier = "C"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d = int(hp["d"])
        self.fc, self.fq = nn.Embedding(2 * self.Nc, d), nn.Embedding(2 * self.Nq, d)
        self.ft, self.fa = nn.Embedding(21, d), nn.Embedding(21, d)
        self.att = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1, bias=False))
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.tc, self.tq = nn.Embedding(self.Nc, d), nn.Embedding(self.Nq, d)
        self.out = mlp_out(3 * d, d, float(hp["dropout"]))

    def forward(self, b):
        q, c, r = b["q"], b["c"], b["r"]
        att = b.get("attempt", torch.ones_like(c)).clamp(0, 20)
        F_ = torch.stack([self.fc(c + self.Nc * r), self.fq(q + self.Nq * r), self.ft(time_bucket(b["t"])), self.fa(att)], 2)
        a = torch.softmax(self.att(F_), 2)
        h, _ = self.lstm((a * F_).sum(2))
        hprev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        p = torch.sigmoid(self.out(torch.cat([hprev, self.tc(c), self.tq(q)], -1)).squeeze(-1)).clone()
        p[:, 0] = 0.5
        return {"prob": p}


class XKT(Base):
    """XKT (Huang et al., TKDE 2024): multi-feature embedding, cognition processing network with learning and
    forgetting gates (elapsed time drives forgetting), MIRT-based neural predictor p = σ(a_q·θ − b_q)."""
    tier = "C"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d, k = int(hp["d"]), int(hp["mirt_dim"])
        self.e_c, self.e_q, self.e_r, self.e_t = nn.Embedding(self.Nc, d), nn.Embedding(self.Nq, d), nn.Embedding(2, d), nn.Embedding(21, d)
        self.learn = nn.Linear(3 * d, d)
        self.forget = nn.Linear(2 * d + d, d)
        self.theta = nn.Linear(d, k)
        self.a_q, self.b_q = nn.Embedding(self.Nq, k), nn.Embedding(self.Nq, 1)
        self.a_c = nn.Embedding(self.Nc, k)

    def forward(self, b):
        q, c, r = b["q"], b["c"], b["r"]
        B, L = q.shape
        tb = self.e_t(time_bucket(b["t"]))
        x = torch.cat([self.e_c(c), self.e_q(q), self.e_r(r)], -1)
        s = torch.zeros(B, self.e_c.embedding_dim, device=q.device)
        states = [s]
        for t in range(L - 1):
            f = torch.sigmoid(self.forget(torch.cat([s, self.e_c(c[:, t + 1]), tb[:, t + 1]], -1)))  # forgetting before t+1
            g = torch.tanh(self.learn(x[:, t]))                                                    # learning gain from t
            s_new = f * s + (1 - f) * g
            s = torch.where(b["valid"][:, t:t + 1], s_new, s)
            states.append(s)
        S = torch.stack(states, 1)                                   # state before each position
        th = self.theta(S)
        a = F.softplus(self.a_q(q) + self.a_c(c))
        p = torch.sigmoid((a * th).sum(-1) - self.b_q(q).squeeze(-1)).clone()
        p[:, 0] = 0.5
        return {"prob": p}


class _PretrainedItemTransformer(Base):
    """Shared backbone for pre-training-based baselines: item embeddings are pre-trained (subclass), then a causal
    transformer KT model (query = target item, keys/values = past interactions) is trained end to end."""

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d = int(hp["d"])
        self.d = d
        self.item = nn.Embedding(self.Nq, d)
        self.resp = nn.Embedding(2, d)
        self.pos = nn.Embedding(self.L, d)
        self.enc = CausalEncoder(d, int(hp.get("heads", 4)), int(hp.get("layers", 2)), float(hp["dropout"]))
        self.out = mlp_out(2 * d, d, float(hp["dropout"]))

    def forward(self, b):
        q, r = b["q"], b["r"]
        pos = self.pos(torch.arange(q.shape[1], device=q.device)).unsqueeze(0)
        e = self.item(q)
        h = self.enc(e + pos, e + self.resp(r) + pos, e + self.resp(r) + pos, strict=True)
        p = torch.sigmoid(self.out(torch.cat([h, e], -1)).squeeze(-1)).clone()
        p[:, 0] = 0.5
        return {"prob": p}


def _train_item_emb(E: nn.Embedding, losses_fn, steps, device, lr=1e-2):
    opt = torch.optim.Adam(E.parameters(), lr=lr)
    for _ in range(steps):
        loss = losses_fn()
        opt.zero_grad(); loss.backward(); opt.step()


class OPKT(_PretrainedItemTransformer):
    """OPKT (Qiu et al., TLT 2024): optimised pre-training of question embeddings (question–skill bipartite relations,
    question–question similarity and question difficulty), then an attentive KT model on the pre-trained embeddings."""
    tier = "C"
    needs_pretrain = True

    def pretrain(self, flat, data, device):
        i2c = torch.as_tensor(self.info["item2concept"], device=device).long()
        diff = torch.as_tensor(self.info["item_difficulty"], device=device, dtype=torch.float32)
        cemb = nn.Embedding(self.Nc, self.d).to(device)
        dh = nn.Linear(self.d, 1).to(device)
        params = list(self.item.parameters()) + list(cemb.parameters()) + list(dh.parameters())
        opt = torch.optim.Adam(params, lr=1e-2)
        for _ in range(int(self.hp.get("pretrain_steps", 500))):
            idx = torch.randint(0, self.Nq, (min(4096, self.Nq),), device=device)
            e = self.item(idx)
            l_qs = F.cross_entropy(e @ cemb.weight.t(), i2c[idx])                         # question–skill
            j = torch.randint(0, self.Nq, idx.shape, device=device)
            same = (i2c[idx] == i2c[j]).float()
            l_qq = F.binary_cross_entropy_with_logits((e * self.item(j)).sum(-1) / math.sqrt(self.d), same)  # question–question
            l_d = F.mse_loss(torch.sigmoid(dh(e).squeeze(-1)), diff[idx])                 # difficulty
            loss = l_qs + l_qq + l_d
            opt.zero_grad(); loss.backward(); opt.step()


class AttnPretrainKT(_PretrainedItemTransformer):
    """AttnPretrain-KT (Zhou et al., Neural Networks 2026): question embeddings pre-trained by attention over a
    heterogeneous graph (question–concept and concept–concept edges) guided by concept labels, then attentive KT."""
    tier = "C"
    needs_pretrain = True

    def pretrain(self, flat, data, device):
        i2c = torch.as_tensor(self.info["item2concept"], device=device).long()
        A = norm_adj(self.Nc, self.info["edges"]).to(device)
        cemb = nn.Parameter(torch.randn(self.Nc, self.d, device=device) * 0.1)
        att = nn.Linear(2 * self.d, 1).to(device)
        cls = nn.Linear(self.d, self.Nc).to(device)
        diff = torch.as_tensor(self.info["item_difficulty"], device=device, dtype=torch.float32)
        dh = nn.Linear(self.d, 1).to(device)
        opt = torch.optim.Adam(list(self.item.parameters()) + [cemb] + list(att.parameters()) + list(cls.parameters()) + list(dh.parameters()), lr=1e-2)
        for _ in range(int(self.hp.get("pretrain_steps", 500))):
            idx = torch.randint(0, self.Nq, (min(4096, self.Nq),), device=device)
            hc = A @ cemb                                         # concept–concept propagation
            e = self.item(idx)
            nb = hc[i2c[idx]]
            a = torch.sigmoid(att(torch.cat([e, nb], -1)))        # attention between question and its concept
            z = e + a * nb
            loss = F.cross_entropy(cls(z), i2c[idx]) + F.mse_loss(torch.sigmoid(dh(z).squeeze(-1)), diff[idx])
            opt.zero_grad(); loss.backward(); opt.step()


class MetaPathKT(_PretrainedItemTransformer):
    """MetaPath-KT / MPSG (Zhu et al., ESWA 2024): four meta-path relation graphs (Q-C-Q, Q-C-C-Q, Q-S+-Q, Q-S−-Q),
    intimacy-weighted neighbour sampling, skip-gram pre-training of exercise embeddings, attentive fusion of the four
    views, then a KT model on the pre-trained embeddings."""
    tier = "C"
    needs_pretrain = True

    def pretrain(self, flat, data, device):
        rng = np.random.default_rng(0)
        i2c = np.asarray(self.info["item2concept"])
        Nq = self.Nq
        # sampled (anchor, context) pairs per meta-path, weighted by co-occurrence intimacy
        pairs = {k: [] for k in ("QCQ", "QCCQ", "QSpQ", "QSnQ")}
        by_c = {}
        for i, cc in enumerate(i2c):
            by_c.setdefault(int(cc), []).append(i)
        nb_c = {}
        for a, b2 in np.asarray(self.info["edges"]).reshape(-1, 2):
            nb_c.setdefault(int(a), []).append(int(b2)); nb_c.setdefault(int(b2), []).append(int(a))
        for i in rng.choice(Nq, min(Nq, 20000), replace=False):
            c = int(i2c[i])
            pairs["QCQ"].append((i, rng.choice(by_c[c])))
            if nb_c.get(c):
                c2 = rng.choice(nb_c[c])
                if by_c.get(int(c2)):
                    pairs["QCCQ"].append((i, rng.choice(by_c[int(c2)])))
        for li in rng.choice(len(flat.offsets) - 1, min(len(flat.offsets) - 1, 5000), replace=False):
            a, b2 = flat.offsets[li], flat.offsets[li + 1]
            m = flat.split[a:b2] == 0
            qs, rs = flat.q[a:b2][m], flat.r[a:b2][m]
            for key, val in (("QSpQ", 1), ("QSnQ", 0)):
                sel = qs[rs == val]
                if len(sel) > 1:
                    for _ in range(min(20, len(sel))):
                        x, y = rng.choice(sel, 2)
                        pairs[key].append((x, y))
        views = nn.ModuleList([nn.Embedding(Nq, self.d) for _ in pairs]).to(device)
        ctx = nn.Embedding(Nq, self.d).to(device)
        opt = torch.optim.Adam(list(views.parameters()) + list(ctx.parameters()), lr=1e-2)
        P = {k: torch.as_tensor(np.asarray(v, dtype=np.int64).reshape(-1, 2), device=device) for k, v in pairs.items()}
        for _ in range(int(self.hp.get("pretrain_steps", 500))):
            loss = 0.0
            for vi, (k, pr) in enumerate(P.items()):
                if len(pr) == 0:
                    continue
                s = pr[torch.randint(0, len(pr), (min(4096, len(pr)),), device=device)]
                pos = (views[vi](s[:, 0]) * ctx(s[:, 1])).sum(-1)
                neg = (views[vi](s[:, 0]) * ctx(torch.randint(0, Nq, (len(s),), device=device))).sum(-1)
                loss = loss + F.softplus(-pos).mean() + F.softplus(neg).mean()   # skip-gram with negative sampling
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():  # [impl] the four views are averaged (the paper's fusion weights are not specified)
            self.item.weight.copy_(torch.stack([v.weight for v in views], 1).mean(1))


class SubjMapKT(Base):
    """SubjMap-KT (Yang et al., EAIT 2025): a subject knowledge map (concept graph) encoded by a GCN gives concept
    representations that enrich question embeddings for a recurrent tracer."""
    tier = "C"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d = int(hp["d"])
        self.ce = nn.Parameter(torch.randn(self.Nc, d) * 0.1)
        self.register_buffer("A", norm_adj(self.Nc, info["edges"]))
        self.g1, self.g2 = nn.Linear(d, d), nn.Linear(d, d)
        self.qe, self.re = nn.Embedding(self.Nq, d), nn.Embedding(2, d)
        self.lstm = nn.LSTM(2 * d, d, batch_first=True)
        self.out = mlp_out(3 * d, d, float(hp["dropout"]))

    def forward(self, b):
        q, c, r = b["q"], b["c"], b["r"]
        z = F.relu(self.A @ self.g1(self.ce))
        z = self.A @ self.g2(z)
        x = torch.cat([z[c] + self.qe(q), self.re(r)], -1)
        h, _ = self.lstm(x)
        hprev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        p = torch.sigmoid(self.out(torch.cat([hprev, z[c], self.qe(q)], -1)).squeeze(-1)).clone()
        p[:, 0] = 0.5
        return {"prob": p}


# =============================================================================== Tier D
class BDGKT(Base):
    """BDGKT (Ou et al., KBS 2026) — reconstruction from title/keywords ('bidirectional dynamic graph',
    'message passing', 'interpretability'): per-learner concept-state graph updated after every interaction, with
    message passing in both directions of the prerequisite graph (forward = prerequisite→dependent, backward =
    dependent→prerequisite) and an interpretable per-concept mastery read-out."""
    tier = "D"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d = int(hp["d"])
        self.d = d
        e = np.asarray(info["directed_edges"]).reshape(-1, 2)
        Af = torch.zeros(self.Nc, self.Nc)
        if len(e):
            Af[e[:, 1], e[:, 0]] = 1  # row = receiver
        self.register_buffer("Af", Af / Af.sum(1, keepdim=True).clamp_min(1))
        self.register_buffer("Ab", Af.t() / Af.t().sum(1, keepdim=True).clamp_min(1))
        self.h0 = nn.Parameter(torch.zeros(self.Nc, d))
        self.xe = nn.Embedding(2 * self.Nc, d)
        self.qe = nn.Embedding(self.Nq, d)
        self.upd = nn.GRUCell(d, d)
        self.mf, self.mb = nn.Linear(d, d), nn.Linear(d, d)
        self.gate = nn.Linear(3 * d, d)
        self.mastery = nn.Linear(d, 1)
        self.out = mlp_out(2 * d + 1, d, float(hp["dropout"]))

    def forward(self, b):
        q, c, r, valid = b["q"], b["c"], b["r"], b["valid"]
        B, L = q.shape
        H = self.h0.unsqueeze(0).expand(B, -1, -1).contiguous()
        probs = [torch.full((B,), 0.5, device=q.device)]
        ar = torch.arange(B, device=q.device)
        for t in range(L - 1):
            if self.training and torch.is_grad_enabled():
                H = _ckpt(self._step, H, c[:, t], r[:, t], valid[:, t], use_reentrant=False)
            else:
                H = self._step(H, c[:, t], r[:, t], valid[:, t])
            hn = H[ar, c[:, t + 1]]
            m = self.mastery(hn)
            probs.append(torch.sigmoid(self.out(torch.cat([hn, self.qe(q[:, t + 1]), m], -1)).squeeze(-1)))
        p = torch.stack(probs, 1)
        ent = -(p * p.clamp_min(1e-7).log() + (1 - p) * (1 - p).clamp_min(1e-7).log())
        return {"prob": p, "unc": ent}  # predictive entropy (used for the equal-access gate, Table D17)


def _bdgkt_step(self, H, ct, rt, vt):
    B = H.shape[0]
    ar = torch.arange(B, device=H.device)
    x = self.xe(ct + self.Nc * rt)
    new = self.upd(x, H[ar, ct])
    Hn = H.clone()
    Hn[ar, ct] = new
    # bidirectional message passing over the prerequisite graph
    mf = self.Af @ self.mf(Hn)
    mb = self.Ab @ self.mb(Hn)
    g = torch.sigmoid(self.gate(torch.cat([Hn, mf, mb], -1)))
    Hn = Hn + g * torch.tanh(mf + mb)
    return torch.where(vt.view(B, 1, 1), Hn, H)


BDGKT._step = _bdgkt_step


class ClusterKT(Base):
    """Cluster-KT (Luo et al., ESWA 2025) — reconstruction from title/keywords (K-means clustering, forgetting
    factor, knowledge decay, state dependence): learner states are softly clustered (differentiable K-means);
    each cluster has its own learning gain and forgetting factor; the state decays with elapsed time before
    each prediction, and the prediction depends on the state and its cluster prototype."""
    tier = "D"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d, K = int(hp["d"]), int(hp["clusters"])
        self.K = K
        self.mu = nn.Parameter(torch.randn(K, d) * 0.1)
        self.f = nn.Parameter(torch.zeros(K))
        self.gain = nn.Parameter(torch.zeros(K))
        self.xe, self.qe, self.ce = nn.Embedding(2 * self.Nc, d), nn.Embedding(self.Nq, d), nn.Embedding(self.Nc, d)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.out = mlp_out(4 * d, d, float(hp["dropout"]))

    def forward(self, b):
        q, c, r, t = b["q"], b["c"], b["r"], b["t"]
        h, _ = self.lstm(self.xe(c + self.Nc * r))
        hprev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        d2 = (hprev.unsqueeze(2) - self.mu.view(1, 1, self.K, -1)).pow(2).sum(-1)
        pi = torch.softmax(-d2, -1)
        dt = torch.cat([torch.zeros_like(t[:, :1]), (t[:, 1:] - t[:, :-1]).clamp_min(0)], 1)
        decay = torch.exp(-(pi * F.softplus(self.f)).sum(-1, keepdim=True) * torch.log1p(dt).unsqueeze(-1))
        gain = 1 + (pi * torch.tanh(self.gain)).sum(-1, keepdim=True)
        hs = hprev * decay * gain
        proto = pi @ self.mu
        p = torch.sigmoid(self.out(torch.cat([hs, proto, self.qe(q), self.ce(c)], -1)).squeeze(-1)).clone()
        p[:, 0] = 0.5
        aux = 1e-3 * (pi * d2).sum(-1).mean() if self.training else 0.0  # K-means compactness
        return {"prob": p, "aux": aux}


class CogSchemaKT(Base):
    """CogSchema-KT (Wang & Ji, ESWA 2026) — reconstruction from title (cognitive schema, hierarchical memory networks,
    learning transfer, multi-level cognitive architecture): a DKVMN-style two-level memory (concept slots and schema
    slots, with a learned soft concept→schema assignment); writes go to both levels and transfer between them."""
    tier = "D"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d, S = int(hp["d"]), int(hp["schemas"])
        self.kc = nn.Embedding(self.Nc, d)
        self.ks = nn.Parameter(torch.randn(S, d) * 0.1)
        self.v0c = nn.Parameter(torch.zeros(self.Nc, d))
        self.v0s = nn.Parameter(torch.zeros(S, d))
        self.xe = nn.Embedding(2 * self.Nc, d)
        self.qe = nn.Embedding(self.Nq, d)
        self.erase, self.add = nn.Linear(d, d), nn.Linear(d, d)
        self.transfer = nn.Linear(d, d)
        self.out = mlp_out(3 * d, d, float(hp["dropout"]))

    def forward(self, b):
        q, c, r, valid = b["q"], b["c"], b["r"], b["valid"]
        B, L = q.shape
        Vc = self.v0c.unsqueeze(0).expand(B, -1, -1).contiguous()
        Vs = self.v0s.unsqueeze(0).expand(B, -1, -1).contiguous()
        A = torch.softmax(self.kc.weight @ self.ks.t(), -1)          # concept -> schema assignment [Nc, S]
        probs = [torch.full((B,), 0.5, device=q.device)]
        for t in range(L - 1):
            if self.training and torch.is_grad_enabled():
                Vc, Vs = _ckpt(self._step, Vc, Vs, A, c[:, t], r[:, t], valid[:, t], use_reentrant=False)
            else:
                Vc, Vs = self._step(Vc, Vs, A, c[:, t], r[:, t], valid[:, t])
            wn = torch.softmax(self.kc(c[:, t + 1]) @ self.kc.weight.t(), -1)
            rc = (wn.unsqueeze(-1) * Vc).sum(1)
            rs = ((wn @ A).unsqueeze(-1) * Vs).sum(1)
            probs.append(torch.sigmoid(self.out(torch.cat([rc, rs, self.qe(q[:, t + 1])], -1)).squeeze(-1)))
        return {"prob": torch.stack(probs, 1)}


def _cog_step(self, Vc, Vs, A, ct, rt, vt):
    B = Vc.shape[0]
    wc = torch.softmax(self.kc(ct) @ self.kc.weight.t(), -1)          # concept-level attention
    ws = wc @ A                                                      # schema-level attention
    x = self.xe(ct + self.Nc * rt)
    e, a = torch.sigmoid(self.erase(x)), torch.tanh(self.add(x))
    Vc_n = Vc * (1 - wc.unsqueeze(-1) * e.unsqueeze(1)) + wc.unsqueeze(-1) * a.unsqueeze(1)
    Vs_n = Vs * (1 - ws.unsqueeze(-1) * e.unsqueeze(1)) + ws.unsqueeze(-1) * a.unsqueeze(1)
    Vc_n = Vc_n + 0.1 * torch.tanh(self.transfer(A @ Vs_n))            # learning transfer schema -> concepts
    m = vt.view(B, 1, 1)
    return torch.where(m, Vc_n, Vc), torch.where(m, Vs_n, Vs)


CogSchemaKT._step = _cog_step


class DualDomainKT(Base):
    """DualDomain-KT (Zhou et al., KBS 2026) — reconstruction from title/keywords (dual-domain knowledge fusion,
    interpretability, knowledge extraction, autoencoder): a concept domain (recurrent, interpretable per-concept
    mastery vector with an auto-encoding reconstruction term) and a question domain (causal attention over past
    questions) fused by a learned gate."""
    tier = "D"

    def __init__(self, info, hp):
        super().__init__(info, hp)
        d = int(hp["d"])
        self.xe = nn.Embedding(2 * self.Nc, d)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.mastery = nn.Linear(d, self.Nc)
        self.dec = nn.Linear(self.Nc, d)
        self.qe, self.re = nn.Embedding(self.Nq, d), nn.Embedding(2, d)
        self.pos = nn.Embedding(self.L, d)
        self.enc = CausalEncoder(d, 4, 1, float(hp["dropout"]))
        self.qout = mlp_out(2 * d, d, float(hp["dropout"]))
        self.diff = nn.Embedding(self.Nq, 1)
        self.gate = nn.Linear(2 * d, 1)

    def forward(self, b):
        q, c, r = b["q"], b["c"], b["r"]
        h, _ = self.lstm(self.xe(c + self.Nc * r))
        hprev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        M = self.mastery(hprev)                                              # per-concept mastery logits
        l_c = torch.gather(M, 2, c.unsqueeze(-1)).squeeze(-1) - self.diff(q).squeeze(-1)
        pos = self.pos(torch.arange(q.shape[1], device=q.device)).unsqueeze(0)
        e = self.qe(q) + pos
        hq = self.enc(e, e + self.re(r), e + self.re(r), strict=True)
        l_q = self.qout(torch.cat([hq, self.qe(q)], -1)).squeeze(-1)
        g = torch.sigmoid(self.gate(torch.cat([hprev, hq], -1))).squeeze(-1)
        p = torch.sigmoid(g * l_c + (1 - g) * l_q).clone()
        p[:, 0] = 0.5
        aux = F.mse_loss(self.dec(torch.sigmoid(M)), hprev.detach()) * 0.1 if self.training else 0.0
        return {"prob": p, "aux": aux}


NEURAL = {"dkt": DKT, "sakt": SAKT, "akt": AKT, "simplekt": SimpleKT, "ukt": UKT, "lhakt": LHAKT,
          "mffa_dkt": MFFADKT, "elakt": ELAKT, "xkt": XKT, "opkt": OPKT, "attnpretrain_kt": AttnPretrainKT,
          "bdgkt": BDGKT, "tgmn": TGMN, "metapath_kt": MetaPathKT, "subjmap_kt": SubjMapKT, "cluster_kt": ClusterKT,
          "cogschema_kt": CogSchemaKT, "dualdomain_kt": DualDomainKT, "qmatrix_kt": QAKT}
HMM = {"bkt": 2, "3s_bkt": 3}
DISPLAY = {"dkt": "DKT", "sakt": "SAKT", "akt": "AKT", "simplekt": "simpleKT", "ukt": "UKT", "lhakt": "L-HAKT",
           "bkt": "BKT", "3s_bkt": "3S-BKT", "mffa_dkt": "MFFA-DKT", "elakt": "ELAKT", "xkt": "XKT", "opkt": "OPKT",
           "attnpretrain_kt": "AttnPretrain-KT", "bdgkt": "BDGKT", "tgmn": "TGMN", "metapath_kt": "MetaPath-KT",
           "subjmap_kt": "SubjMap-KT", "cluster_kt": "Cluster-KT", "cogschema_kt": "CogSchema-KT",
           "dualdomain_kt": "DualDomain-KT", "qmatrix_kt": "QmatrixKT"}
