#!/usr/bin/env python3
"""
07_crdrp_model.py
=================
crDRP model definition (compartment-resolved drug-response predictor).

Each sample = (cell line n, drug d):
  pi_n  : R^8       compartment proportions (simplex)
  Z_n   : R^{8×Dz}  per-compartment expression (Method A, BayesPrism Z̃ → shared PCA)
  phi_d : R^Dd      drug features (morgan2048_mordred → PCA)

Forward (architecture finalized by Yi Chen, 2026-05-28):
  d_emb = MLP_drug(phi_d)                              ∈ R^64
  h_k   = MLP_enc([Z_n,k ; e_k]),  k=1..8 (SHARED)     ∈ R^64   e_k = learnable 16-d compartment-ID
  c_k   = MLP_contrib([h_k ; d_emb])  (SHARED)         ∈ R      per-compartment contribution scalar
  alpha = softmax(MLP_attn(d_emb))                     ∈ Δ^8    drug-specific compartment attention
  b     = MLP_bias(d_emb)                              ∈ R      drug main-effect bias (eats 56.8% variance)
  r_hat = b + Σ_k ( alpha_k · pi_n,k · c_k )

Design notes:
  - bias b absorbs the cross-drug main effect so the Σ term learns cross-cell residual.
  - aggregation is NOT renormalized: α·π inner product ≤ 1; if a drug's target
    compartment is absent (high α, low π) the term shrinks → prediction falls back
    to b (target-presence coupling — the core mechanism over a plain joint model).
  - compartment encoder fully SHARED across 8 compartments + ID embedding → ~16k params.
  - returns (r_hat, alpha, c) so Fig 6 interpretability can read α and c_k.

Loss: Huber(r_hat, AUC) + lambda·||alpha||_1   (weight_decay handled by optimizer).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(dims, dropout=0.3, final_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        is_last = (i == len(dims) - 2)
        if (not is_last) or final_act:
            layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class CrDRP(nn.Module):
    def __init__(self, n_compartments=8, z_dim=64, drug_dim=116,
                 id_dim=16, emb_dim=64, hidden=64, dropout=0.35,
                 no_attn=False, no_prop=False, no_bias=False):
        super().__init__()
        self.K = n_compartments
        self.z_dim = z_dim
        # ablation switches
        self.no_attn = no_attn   # alpha fixed uniform 1/K
        self.no_prop = no_prop   # drop pi weighting
        self.no_bias = no_bias   # drop drug main-effect bias
        # compartment-ID embeddings e_k
        self.comp_id = nn.Parameter(torch.randn(n_compartments, id_dim) * 0.1)
        # drug encoder
        self.mlp_drug = mlp([drug_dim, hidden, emb_dim], dropout, final_act=True)
        # shared compartment encoder: [Z_k ; e_k] -> h_k
        self.mlp_enc = mlp([z_dim + id_dim, hidden, emb_dim], dropout, final_act=True)
        # shared contribution head: [h_k ; d_emb] -> scalar c_k
        self.mlp_contrib = mlp([emb_dim + emb_dim, hidden, 1], dropout, final_act=False)
        # drug-specific attention over compartments
        self.mlp_attn = mlp([emb_dim, hidden, n_compartments], dropout, final_act=False)
        # drug main-effect bias
        self.mlp_bias = mlp([emb_dim, hidden, 1], dropout, final_act=False)

    def forward(self, pi, Z, phi):
        """pi: (B,8)  Z: (B,8,z_dim)  phi: (B,drug_dim)
        returns r_hat (B,), alpha (B,8), c (B,8)."""
        B = pi.shape[0]
        d_emb = self.mlp_drug(phi)                            # (B, emb)
        # compartment encoder (shared) over K compartments
        eid = self.comp_id.unsqueeze(0).expand(B, -1, -1)     # (B,8,id)
        enc_in = torch.cat([Z, eid], dim=-1)                  # (B,8,z+id)
        h = self.mlp_enc(enc_in.reshape(B * self.K, -1)).reshape(B, self.K, -1)  # (B,8,emb)
        # contribution c_k = f([h_k ; d_emb])
        d_rep = d_emb.unsqueeze(1).expand(-1, self.K, -1)     # (B,8,emb)
        contrib_in = torch.cat([h, d_rep], dim=-1)            # (B,8,2*emb)
        c = self.mlp_contrib(contrib_in.reshape(B * self.K, -1)).reshape(B, self.K)  # (B,8)
        # attention + bias (with ablation switches)
        if self.no_attn:
            alpha = torch.full_like(c, 1.0 / self.K)          # uniform
        else:
            alpha = F.softmax(self.mlp_attn(d_emb), dim=-1)   # (B,8)
        b = torch.zeros(B, device=pi.device) if self.no_bias else self.mlp_bias(d_emb).squeeze(-1)
        weight = alpha if self.no_prop else (alpha * pi)      # drop pi weighting if no_prop
        r_hat = b + (weight * c).sum(dim=-1)                  # (B,)
        return r_hat, alpha, c


class BulkDRP(nn.Module):
    """crDRP-bulk ablation: bulk expression (PCA) + drug → AUC, matched capacity,
    same bias-term structure. No compartments. MLP([bulk_emb ; drug_emb]) → b + residual."""
    def __init__(self, bulk_dim=40, drug_dim=116, emb_dim=64, hidden=64, dropout=0.35):
        super().__init__()
        self.mlp_drug = mlp([drug_dim, hidden, emb_dim], dropout, final_act=True)
        self.mlp_bulk = mlp([bulk_dim, hidden, emb_dim], dropout, final_act=True)
        self.mlp_head = mlp([emb_dim + emb_dim, hidden, hidden, 1], dropout, final_act=False)
        self.mlp_bias = mlp([emb_dim, hidden, 1], dropout, final_act=False)

    def forward(self, bulk, phi):
        d = self.mlp_drug(phi); u = self.mlp_bulk(bulk)
        b = self.mlp_bias(d).squeeze(-1)
        r = b + self.mlp_head(torch.cat([u, d], dim=-1)).squeeze(-1)
        return r


def crdrp_loss(r_hat, y, alpha, lam=0.05, huber_delta=0.05):
    huber = F.huber_loss(r_hat, y, delta=huber_delta)
    l1 = alpha.abs().sum(dim=-1).mean()
    return huber + lam * l1, huber.item(), l1.item()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(7)
    m = CrDRP(z_dim=64, drug_dim=116)
    print(f"crDRP parameter count: {count_params(m):,}")
    # smoke test
    B = 32
    pi = F.softmax(torch.randn(B, 8), dim=-1)
    Z = torch.randn(B, 8, 64)
    phi = torch.randn(B, 116)
    r, a, c = m(pi, Z, phi)
    print(f"r_hat {tuple(r.shape)}, alpha {tuple(a.shape)} (rowsum~{a.sum(-1).mean():.3f}), c {tuple(c.shape)}")
    loss, h, l1 = crdrp_loss(r, torch.rand(B), a)
    print(f"loss {loss.item():.4f} (huber {h:.4f}, l1 {l1:.4f})")
    # per-module param breakdown
    for name, mod in m.named_children():
        n = sum(p.numel() for p in mod.parameters())
        print(f"  {name}: {n:,}")
    print(f"  comp_id: {m.comp_id.numel():,}")
