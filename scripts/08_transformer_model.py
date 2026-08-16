#!/usr/bin/env python3
"""
08_transformer_model.py
=======================
Second, architecturally-distinct compartment-aware drug-response predictor, built to
stress-test the crDRP negative result on a different aggregation mechanism.

crDRP aggregates compartments additively and INDEPENDENTLY:
    r_hat = b(d) + Σ_k α_k(d) · π_k · c_k        (compartments never interact)

This model lets compartments INTERACT via self-attention. Each compartment is a token;
the drug is a token; a TransformerEncoder runs self-attention over [8 compartment tokens
+ 1 drug token], so the predictor can model arbitrary cross-compartment dependencies
(e.g. malignant-high AND CAF-high jointly) that crDRP structurally cannot. This is a
mechanism change, not a hyper-parameter change.

To keep the comparison to crDRP fair, this model keeps an explicit drug-main-effect bias
term b(d) (crDRP's b eats ~57% of AUC variance); the transformer learns the cross-cell
residual on top of it.

Full (compartment-aware):
  drug_in   = Linear(phi)                                   ∈ R^64   (drug embedding)
  b         = bias_head(drug_in)                            ∈ R      (drug main effect)
  tok_k     = Linear([Z_k ; π_k]) + comp_id_k,  k=1..8      ∈ R^64   (compartment tokens)
  tok_drug  = drug_in + drug_marker                         ∈ R^64
  H         = TransformerEncoder([tok_1..tok_8 ; tok_drug]) (self-attention, 2 layers)
  resid     = resid_head(H_drug)                            ∈ R      (drug-token readout)
  r_hat     = b + resid

Bulk variant (matched-capacity, compartment structure removed):
  identical transformer; the 8 compartment tokens are replaced by ONE bulk token
  Linear(bulk_PCA) + bulk_marker. 2 tokens [bulk ; drug]. Same depth/width/heads, same
  bias + readout. Transformer attn/FFN weights are token-count-independent, so full and
  bulk differ only by the input projection + token-id params (negligible) → matched.

Loss: Huber(delta=0.05); weight_decay handled by optimizer.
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


def _encoder(d_model, nhead, dim_ff, nlayers, dropout):
    layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
        dropout=dropout, activation="gelu", batch_first=True,
        norm_first=True)  # pre-LN: more stable on small data
    return nn.TransformerEncoder(layer, num_layers=nlayers)


class TransformerDRP(nn.Module):
    """Compartment-aware transformer (FULL)."""
    def __init__(self, n_compartments=8, z_dim=64, drug_dim=116,
                 d_model=64, nhead=4, dim_ff=128, nlayers=2, dropout=0.3):
        super().__init__()
        self.K = n_compartments
        self.drug_proj = nn.Linear(drug_dim, d_model)
        self.comp_proj = nn.Linear(z_dim + 1, d_model)            # [Z_k ; pi_k] -> token
        self.comp_id   = nn.Parameter(torch.randn(n_compartments, d_model) * 0.1)
        self.drug_marker = nn.Parameter(torch.randn(d_model) * 0.1)
        self.encoder = _encoder(d_model, nhead, dim_ff, nlayers, dropout)
        self.bias_head  = mlp([d_model, d_model, 1], dropout, final_act=False)
        self.resid_head = mlp([d_model, d_model, 1], dropout, final_act=False)

    def forward(self, pi, Z, phi):
        """pi:(B,8)  Z:(B,8,z)  phi:(B,drug_dim) -> r_hat (B,)."""
        B = pi.shape[0]
        drug_in = self.drug_proj(phi)                              # (B,d)
        b = self.bias_head(drug_in).squeeze(-1)                    # (B,)
        comp_in = torch.cat([Z, pi.unsqueeze(-1)], dim=-1)         # (B,8,z+1)
        comp_tok = self.comp_proj(comp_in) + self.comp_id.unsqueeze(0)  # (B,8,d)
        drug_tok = (drug_in + self.drug_marker).unsqueeze(1)       # (B,1,d)
        tokens = torch.cat([comp_tok, drug_tok], dim=1)            # (B,9,d)
        H = self.encoder(tokens)                                   # (B,9,d)
        resid = self.resid_head(H[:, -1, :]).squeeze(-1)           # drug-token readout
        return b + resid


class TransformerBulkDRP(nn.Module):
    """Matched-capacity bulk transformer (compartment structure removed)."""
    def __init__(self, bulk_dim=40, drug_dim=116,
                 d_model=64, nhead=4, dim_ff=128, nlayers=2, dropout=0.3):
        super().__init__()
        self.drug_proj = nn.Linear(drug_dim, d_model)
        self.bulk_proj = nn.Linear(bulk_dim, d_model)
        self.bulk_marker = nn.Parameter(torch.randn(d_model) * 0.1)
        self.drug_marker = nn.Parameter(torch.randn(d_model) * 0.1)
        self.encoder = _encoder(d_model, nhead, dim_ff, nlayers, dropout)
        self.bias_head  = mlp([d_model, d_model, 1], dropout, final_act=False)
        self.resid_head = mlp([d_model, d_model, 1], dropout, final_act=False)

    def forward(self, bulk, phi):
        B = bulk.shape[0]
        drug_in = self.drug_proj(phi)
        b = self.bias_head(drug_in).squeeze(-1)
        bulk_tok = (self.bulk_proj(bulk) + self.bulk_marker).unsqueeze(1)  # (B,1,d)
        drug_tok = (drug_in + self.drug_marker).unsqueeze(1)              # (B,1,d)
        tokens = torch.cat([bulk_tok, drug_tok], dim=1)                   # (B,2,d)
        H = self.encoder(tokens)
        resid = self.resid_head(H[:, -1, :]).squeeze(-1)
        return b + resid


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(7)
    full = TransformerDRP(); bulk = TransformerBulkDRP()
    print(f"TransformerDRP (full) params: {count_params(full):,}")
    print(f"TransformerBulkDRP    params: {count_params(bulk):,}")
    B = 32
    pi = F.softmax(torch.randn(B, 8), -1); Z = torch.randn(B, 8, 64); phi = torch.randn(B, 116)
    r = full(pi, Z, phi); print("full r_hat", tuple(r.shape))
    rb = bulk(torch.randn(B, 40), phi); print("bulk r_hat", tuple(rb.shape))
    for name, mod in full.named_children():
        print(f"  full.{name}: {sum(p.numel() for p in mod.parameters()):,}")
