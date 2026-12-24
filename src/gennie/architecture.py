"""GENNIE hierarchical attention architecture, tokenization, and uncertainty propagation.

Data flow at a glance:
  1. ``prepare_tokens`` maps observable bins ``(B, J, N)`` into standardized
     tokens ``(B, J, N, 4) = (u_lam, v_dlam, r_norm, u_sig)``, keeping transit
     depths strictly linear so noisy negative points are never clipped.
  2. Intra-visit spectral self-attention encodes arbitrary native binnings
     into one embedding per visit ``h_pool (B, J, d_model)``.
  3. Inter-visit bounded cosine self-attention (``CosineVisitEncoderLayer``)
     shares information across transits to separate the common planetary signal
     from visit-specific stellar contamination and baseline offsets.
  4. Three decoder heads predict standardized ``f_p (B, 500)``,
     ``f_eps (B, J, 500)``, and ``f_b (B, J)``.
  5. ``predict_with_uncertainty`` projects ``eps_hat`` onto the native bins via
     ``R(P_hat * eps_hat) / R(P_hat)``, combines epistemic (MC Dropout) and
     aleatoric (input + catalog-depth perturbations) uncertainties, and returns
     the native-bin corrected spectrum ``C = (y - b_hat) / eps_eff``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .catalog import D_REF_TRAPPIST1E, WL_BOUNDS_UM_DEFAULT
from .operators import project_effective_factor_torch

U_SIG_MODE_DEFAULT: str = "log"
U_SIG_LOG_EPS_DEFAULT: float = 1.0e-4
MU_U_REF_DEFAULT: float = 0.0
S_U_REF_DEFAULT: float = 0.015

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "in_features": 4,
    "d_model": 768,
    "nhead": 6,
    "spectral_layers": 2,
    "visit_layers": 2,
    "dim_feedforward": 1536,
    "decoder_hidden_dim": 600,
    "decoder_num_layers": 4,
    "decoder_residual": True,
    "dropout": 0.05,
    "decoder_mc_dropout": 0.40,
    "m_points": 500,
    "visit_tau_init": 8.0,
    "visit_tau_max": 16.0,
    "visit_drop_key": 0.10,
    "visit_layerscale_init": 0.15,
    "enable_offset_head": True,
}


class _ResidualDecoderBlock(nn.Module):
    """Refine a hidden vector in the planetary and stellar-factor decoders.

    The block preserves the input shape. It adds a learned update to the input
    through a skip connection: ``x + Dropout(SiLU(Linear(LayerNorm(x))))``.
    """

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual update to activations ``(B, ..., dim)``."""
        return x + self.drop(self.act(self.linear(self.norm(x))))


def build_decoder_mlp(
    in_dim: int,
    out_dim: int,
    *,
    hidden_dim: int = 600,
    num_hidden_layers: int = 4,
    input_dropout: float = 0.05,
    residual_dropout: float = 0.40,
    residual: bool = True,
) -> nn.Sequential:
    """Build an MLP decoder for a planetary or stellar-factor prediction.

    in_dim and out_dim give the input and output feature counts. hidden_dim
    and num_hidden_layers control the hidden representation; input_dropout and
    residual_dropout set dropout probabilities. When residual is true the
    hidden layers use residual blocks. Return a torch.nn.Sequential module.
    """
    if num_hidden_layers < 1:
        raise ValueError("num_hidden_layers must be >= 1.")

    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(float(input_dropout)),
    ]
    for _ in range(num_hidden_layers - 1):
        if residual:
            layers.append(
                _ResidualDecoderBlock(hidden_dim, float(residual_dropout))
            )
        else:
            layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(float(residual_dropout)),
                ]
            )
    if residual:
        layers.append(nn.LayerNorm(hidden_dim))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class CosineVisitEncoderLayer(nn.Module):
    """SwinV2-style inter-visit Transformer block with bounded cosine attention.

    Each token represents an entire visit rather than an individual wavelength
    bin. The layer maps visit embeddings of shape (B, J, d_model) to contextual
    embeddings of the same shape. A visit mask can mark padding, and attention
    weights can be returned for inspection.

    Combines L2-normalized queries and keys with bounded per-head temperature
    ``tau in (1, tau_max)``, learnable diagonal self-bias, stochastic DropKey
    masking during training, affine-free post-branch LayerNorm, and bounded
    LayerScale in ``(0, 0.5)`` to prevent rank-1 attention collapse at small ``J``.
    """

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 6,
        dim_feedforward: int = 1536,
        dropout: float = 0.05,
        tau_init: float = 8.0,
        tau_max: float = 16.0,
        drop_key: float = 0.10,
        init_ls: float = 0.15,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            )
        if not (1.0 < float(tau_init) < float(tau_max)):
            raise ValueError(
                f"Expected 1.0 < tau_init ({tau_init}) < tau_max ({tau_max})."
            )
        self.ls_max = 0.5
        if not (0.0 < float(init_ls) < self.ls_max):
            raise ValueError(
                f"Expected 0.0 < init_ls ({init_ls}) < {self.ls_max}."
            )

        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.tau_min = 1.0
        self.tau_max = float(tau_max)
        self.drop_key = float(drop_key)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.post_norm1 = nn.LayerNorm(self.d_model, elementwise_affine=False)
        self.post_norm2 = nn.LayerNorm(self.d_model, elementwise_affine=False)

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)

        p_init = (float(tau_init) - self.tau_min) / (
            self.tau_max - self.tau_min
        )
        logit_init = math.log(p_init / (1.0 - p_init))
        self.tau_logit = nn.Parameter(
            torch.full((self.nhead, 1, 1), logit_init)
        )
        self.self_bias = nn.Parameter(torch.zeros(self.nhead))

        ls_p = float(init_ls) / self.ls_max
        ls_logit = math.log(ls_p / (1.0 - ls_p))
        self.attn_dropout = nn.Dropout(float(dropout))
        self.resid_dropout = nn.Dropout(float(dropout))
        self.ls_attn_logit = nn.Parameter(
            torch.full((self.d_model,), ls_logit)
        )

        self.ff_linear1 = nn.Linear(self.d_model, int(dim_feedforward))
        self.ff_dropout = nn.Dropout(float(dropout))
        self.ff_linear2 = nn.Linear(int(dim_feedforward), self.d_model)
        self.ls_ff_logit = nn.Parameter(torch.full((self.d_model,), ls_logit))

    def current_tau(self) -> torch.Tensor:
        """Return bounded per-head temperature ``(nhead, 1, 1)``."""
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(
            self.tau_logit
        )

    def current_layerscale(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(ls_attn, ls_ff)`` strictly bounded in ``(0, ls_max)``."""
        return (
            self.ls_max * torch.sigmoid(self.ls_attn_logit),
            self.ls_max * torch.sigmoid(self.ls_ff_logit),
        )

    def forward(
        self,
        x: torch.Tensor,
        visit_mask: torch.Tensor | None = None,
        *,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply bounded cosine self-attention across visits ``(B, J, d_model)``."""
        bsz, j_len, d_model = x.shape
        h = self.norm1(x)

        q = (
            self.q_proj(h)
            .view(bsz, j_len, self.nhead, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(h)
            .view(bsz, j_len, self.nhead, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(h)
            .view(bsz, j_len, self.nhead, self.head_dim)
            .transpose(1, 2)
        )

        q_norm = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6)
        k_norm = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6)
        tau = self.current_tau().float().unsqueeze(0)

        scores = torch.matmul(q_norm, k_norm.transpose(-2, -1)) * tau
        eye = torch.eye(j_len, dtype=scores.dtype, device=scores.device).view(
            1, 1, j_len, j_len
        )
        scores = (
            scores + self.self_bias.float().view(1, self.nhead, 1, 1) * eye
        )

        if visit_mask is not None:
            vm_bool = visit_mask.to(torch.bool)
            key_valid = vm_bool.view(bsz, 1, 1, j_len).expand(
                bsz, self.nhead, j_len, j_len
            )
        else:
            vm_bool = None
            key_valid = torch.ones(
                (bsz, self.nhead, j_len, j_len),
                dtype=torch.bool,
                device=scores.device,
            )

        if self.training and self.drop_key > 0.0 and j_len > 1:
            drop = torch.rand_like(scores) < self.drop_key
            keep = (~drop) & key_valid
            all_dropped = ~keep.any(dim=-1, keepdim=True)
            if all_dropped.any():
                rand_pick = torch.rand_like(scores).masked_fill(
                    ~key_valid, -1.0
                )
                fallback = F.one_hot(
                    rand_pick.argmax(dim=-1), num_classes=j_len
                ).to(torch.bool)
                keep = torch.where(all_dropped, fallback, keep)
            scores = scores.masked_fill(~keep, -1e4)
        elif vm_bool is not None:
            scores = scores.masked_fill(~key_valid, -1e4)

        attn_probs = torch.softmax(scores, dim=-1)
        attn_drop = self.attn_dropout(attn_probs).to(v.dtype)
        ctx = (
            torch.matmul(attn_drop, v)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, j_len, d_model)
        )
        attn_out = self.post_norm1(self.out_proj(ctx))

        ls_attn, ls_ff = self.current_layerscale()
        x = x + ls_attn.to(x.dtype) * self.resid_dropout(attn_out)
        ff = self.ff_linear2(
            self.ff_dropout(F.gelu(self.ff_linear1(self.norm2(x))))
        )
        x = x + ls_ff.to(x.dtype) * self.resid_dropout(self.post_norm2(ff))

        if vm_bool is not None:
            x = torch.where(vm_bool.unsqueeze(-1), x, torch.zeros_like(x))

        if return_attn:
            return x, attn_probs
        return x


class GENNIENet(nn.Module):
    """GENNIE hierarchical attention network for multi-visit decontamination.

    First, spectral attention contextualizes the bins within each visit. Mean
    pooling gives one embedding per visit, which is fused with the catalog
    depth and its uncertainty. Inter-visit attention then builds contextual
    visit embeddings and a shared campaign summary. The planetary decoder
    uses the shared summary. The stellar-factor and offset decoders also use
    the local and contextual embeddings for each visit.

    B is the batch size, J the number of visits, and N the number of observed
    bins. The frozen model uses two layers and six heads at each attention
    stage, embedding width 768, and 500 internal wavelength bins.

    Parameters match the published checkpoint state_dict exactly (130 tensors,
    27,154,571 trainable parameters in the default configuration).

    Inputs
    ------
    x : torch.Tensor
        Standardized observable tokens ``(B, J, N, 4)`` containing
        ``(u_lam, v_dlam, r_norm, u_sig)``.
    l_ref : torch.Tensor
        Standardized log catalog transit depth ``(B, 1)``.
    u_ref : torch.Tensor | None
        Standardized relative catalog depth uncertainty ``(B, 1)``.

    Outputs
    -------
    dict[str, torch.Tensor]
        Standardized predictions ``f_p (B, 500)``, ``f_eps (B, J, 500)``,
        ``f_b (B, J)``, and latent summaries ``h_pool``, ``u_visit``,
        ``c_visit``, ``z_global``.
    """

    def __init__(
        self,
        in_features: int = 4,
        d_model: int = 768,
        nhead: int = 6,
        spectral_layers: int = 2,
        visit_layers: int = 2,
        dim_feedforward: int = 1536,
        decoder_hidden_dim: int = 600,
        decoder_num_layers: int = 4,
        decoder_residual: bool = True,
        dropout: float = 0.05,
        decoder_input_dropout: float | None = None,
        decoder_mc_dropout: float = 0.40,
        m_points: int = 500,
        head_dim: int | None = None,
        visit_tau_init: float = 8.0,
        visit_tau_max: float = 16.0,
        visit_drop_key: float = 0.10,
        visit_layerscale_init: float = 0.15,
        enable_offset_head: bool = True,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            )
        computed_head_dim = d_model // nhead
        if head_dim is not None and int(head_dim) != computed_head_dim:
            raise ValueError(
                f"head_dim ({head_dim}) does not match "
                f"d_model // nhead ({computed_head_dim})."
            )
        head_dim = computed_head_dim
        if head_dim % 8 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be a multiple of 8 for SDPA."
            )

        dec_in_drop = float(
            dropout if decoder_input_dropout is None else decoder_input_dropout
        )
        self.wl_feat_dim = 9
        self.model_config: dict[str, Any] = {
            "in_features": int(in_features),
            "d_model": int(d_model),
            "nhead": int(nhead),
            "head_dim": int(head_dim),
            "spectral_layers": int(spectral_layers),
            "visit_layers": int(visit_layers),
            "dim_feedforward": int(dim_feedforward),
            "decoder_hidden_dim": int(decoder_hidden_dim),
            "decoder_num_layers": int(decoder_num_layers),
            "decoder_residual": bool(decoder_residual),
            "dropout": float(dropout),
            "decoder_input_dropout": dec_in_drop,
            "decoder_mc_dropout": float(decoder_mc_dropout),
            "m_points": int(m_points),
            "visit_tau_init": float(visit_tau_init),
            "visit_tau_max": float(visit_tau_max),
            "visit_drop_key": float(visit_drop_key),
            "visit_layerscale_init": float(visit_layerscale_init),
            "enable_offset_head": bool(enable_offset_head),
            "use_dref_uncertainty_input": True,
            "wl_feat_dim": self.wl_feat_dim,
        }

        # Preserve attribute names verbatim so frozen checkpoint state_dicts load strictly.
        self.token_mlp = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        spec_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spectral_attn = nn.TransformerEncoder(
            spec_layer, num_layers=spectral_layers, enable_nested_tensor=False
        )
        self.pool_dropout = nn.Dropout(dropout)

        self.visit_mlp = nn.Sequential(
            nn.Linear(d_model + 2, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        self.visit_attn = nn.ModuleList(
            [
                CosineVisitEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    tau_init=visit_tau_init,
                    tau_max=visit_tau_max,
                    drop_key=visit_drop_key,
                    init_ls=visit_layerscale_init,
                )
                for _ in range(visit_layers)
            ]
        )
        self.visit_pool_dropout = nn.Dropout(dropout)

        self.global_mlp = nn.Sequential(
            nn.Linear(d_model + 3, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        self.decoder_p = build_decoder_mlp(
            d_model,
            m_points,
            hidden_dim=decoder_hidden_dim,
            num_hidden_layers=decoder_num_layers,
            input_dropout=dec_in_drop,
            residual_dropout=decoder_mc_dropout,
            residual=decoder_residual,
        )
        self.decoder_eps = build_decoder_mlp(
            d_model * 3,
            m_points,
            hidden_dim=decoder_hidden_dim,
            num_hidden_layers=decoder_num_layers,
            input_dropout=dec_in_drop,
            residual_dropout=decoder_mc_dropout,
            residual=decoder_residual,
        )

        self.decoder_b = nn.Sequential(
            nn.Linear(d_model * 3 + self.wl_feat_dim, 256),
            nn.SiLU(),
            nn.Dropout(float(decoder_mc_dropout)),
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Dropout(float(decoder_mc_dropout)),
            nn.LayerNorm(256),
            nn.Linear(256, 1),
        )
        self.decoder_b_skip = nn.Linear(self.wl_feat_dim, 1)
        with torch.no_grad():
            last_lin = self.decoder_b[-1]
            if isinstance(last_lin, nn.Linear):
                last_lin.weight.mul_(0.10)
                last_lin.bias.zero_()
            self.decoder_b_skip.weight.zero_()
            self.decoder_b_skip.bias.zero_()

    def _extract_wl_features(
        self,
        x: torch.Tensor,
        f_p: torch.Tensor,
        f_eps: torch.Tensor,
        u_ref_col: torch.Tensor,
        visit_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build nine auxiliary features per visit for the offset decoder.

        The features include six summaries of the observed relative depths,
        two means of standardized model predictions (planetary depth and
        stellar factor), and the encoded catalog depth uncertainty.
        """
        bsz, j_visits, n_bins, _ = x.shape
        r_norm = x[..., 2]  # (B, J, N)
        n1 = max(1, n_bins // 3)
        n2 = max(n1 + 1, (2 * n_bins) // 3)

        r_mean = r_norm.mean(dim=-1, keepdim=True)
        if visit_mask is None:
            r_camp_mean = r_mean.mean(dim=1, keepdim=True)
        else:
            vm_f = visit_mask.to(r_mean.dtype).unsqueeze(-1)
            r_camp_mean = (r_mean * vm_f).sum(dim=1, keepdim=True) / vm_f.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
        r_rel_camp = r_mean - r_camp_mean
        r_std = r_norm.std(dim=-1, keepdim=True, unbiased=False)
        r_blue = r_norm[..., :n1].mean(dim=-1, keepdim=True)
        r_mid = r_norm[..., n1:n2].mean(dim=-1, keepdim=True)
        r_red = r_norm[..., n2:].mean(dim=-1, keepdim=True)

        f_p_mean = (
            f_p.mean(dim=-1, keepdim=True)
            .unsqueeze(1)
            .expand(bsz, j_visits, 1)
        )
        f_eps_mean = f_eps.mean(dim=-1, keepdim=True)

        return torch.cat(
            [
                r_mean,
                r_rel_camp,
                r_std,
                r_blue,
                r_mid,
                r_red,
                f_p_mean,
                f_eps_mean,
                u_ref_col,
            ],
            dim=-1,
        )

    def forward(
        self,
        x: torch.Tensor,
        l_ref: torch.Tensor,
        u_ref: torch.Tensor | None = None,
        visit_mask: torch.Tensor | None = None,
        *,
        return_visit_attn: bool = False,
    ) -> dict[str, Any]:
        """Predict planetary shape, stellar factors and offsets from tokens.

        x has shape (B, J, N, 4), or (B, N, 4) for one visit. l_ref and
        optional u_ref are standardized reference-depth inputs, shape (B, 1).
        visit_mask marks valid visits when campaigns are padded, shape (B, J).
        The dictionary includes standardized predictions f_p (B, 500), f_eps
        (B, J, 500), f_b (B, J), and intermediate visit and global embeddings.
        When requested, visit_attn_weights contains the attention per layer.
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)
        bsz, j_visits, n_bins, in_ch = x.shape
        d_model = int(self.model_config["d_model"])

        if u_ref is None:
            u_ref_2d = l_ref.new_zeros((bsz, 1))
        else:
            u_ref_2d = u_ref.reshape(bsz, 1).to(dtype=x.dtype, device=x.device)

        # Encode each visit's wavelength bins before attention across visits.
        x_flat = x.reshape(bsz * j_visits, n_bins, in_ch)
        bin_emb = self.token_mlp(x_flat)
        contextual_bins = self.spectral_attn(bin_emb)

        h_pool = self.pool_dropout(contextual_bins.mean(dim=1)).reshape(
            bsz, j_visits, d_model
        )

        l_ref_col = l_ref.reshape(bsz, 1, 1).expand(bsz, j_visits, 1)
        u_ref_col = u_ref_2d.reshape(bsz, 1, 1).expand(bsz, j_visits, 1)
        u_visit = self.visit_mlp(
            torch.cat([h_pool, l_ref_col, u_ref_col], dim=-1)
        )

        # Share information across valid visits, then pool a campaign summary.
        vm = visit_mask.to(torch.bool) if visit_mask is not None else None
        c_visit = u_visit
        visit_attn_weights: list[torch.Tensor] = []
        for v_layer in self.visit_attn:
            if return_visit_attn:
                c_visit, attn_w = v_layer(
                    c_visit, visit_mask=vm, return_attn=True
                )
                visit_attn_weights.append(attn_w)
            else:
                c_visit = v_layer(c_visit, visit_mask=vm, return_attn=False)

        if vm is None:
            c_bar = self.visit_pool_dropout(c_visit.mean(dim=1))
            j_count = torch.full(
                (bsz, 1), float(j_visits), dtype=x.dtype, device=x.device
            )
        else:
            c_visit = torch.where(
                vm.unsqueeze(-1), c_visit, torch.zeros_like(c_visit)
            )
            valid_counts = vm.sum(dim=1, keepdim=True).clamp_min(1).to(x.dtype)
            c_bar = self.visit_pool_dropout(c_visit.sum(dim=1) / valid_counts)
            j_count = valid_counts

        log_1p_j = torch.log1p(j_count)
        z_global = self.global_mlp(
            torch.cat(
                [c_bar, l_ref.reshape(bsz, 1), log_1p_j, u_ref_2d], dim=-1
            )
        )

        # The planetary head is shared; stellar factors and offsets are per visit.
        f_p = self.decoder_p(z_global)
        z_exp = z_global.unsqueeze(1).expand(bsz, j_visits, d_model)
        eps_in = torch.cat([h_pool, c_visit, z_exp], dim=-1)
        f_eps = self.decoder_eps(eps_in)

        if self.model_config.get("enable_offset_head", True):
            wl_feats = self._extract_wl_features(
                x, f_p, f_eps, u_ref_col, visit_mask=vm
            )
            b_in = torch.cat([eps_in, wl_feats], dim=-1)
            f_b = (
                self.decoder_b(b_in) + self.decoder_b_skip(wl_feats)
            ).squeeze(-1)
        else:
            f_b = f_p.new_zeros((bsz, j_visits))

        result: dict[str, Any] = {
            "f_p": f_p,
            "f_eps": f_eps,
            "f_b": f_b,
            "h_pool": h_pool,
            "u_visit": u_visit,
            "c_visit": c_visit,
            "z_global": z_global,
        }
        if return_visit_attn:
            result["visit_attn_weights"] = visit_attn_weights
        return result


def encode_u_sig_torch(
    sig_rel: torch.Tensor, stats: dict[str, Any]
) -> torch.Tensor:
    """Encode relative bin uncertainty ``sigma / D_ref`` in PyTorch (``log`` or ``linear``)."""
    sig_pos = torch.clamp(sig_rel, min=0.0)
    mode = str(stats.get("u_sig_mode", U_SIG_MODE_DEFAULT)).strip().lower()
    if mode == "log":
        eps_floor = float(stats.get("u_sig_log_eps", U_SIG_LOG_EPS_DEFAULT))
        mu_ln = float(stats["mu_ln_sig_rel"])
        s_ln = max(float(stats["s_ln_sig_rel"]), 1e-6)
        return (torch.log(sig_pos + eps_floor) - mu_ln) / s_ln
    if mode == "linear":
        mu_lin = float(stats["mu_sig_rel"])
        s_lin = max(float(stats["s_sig_rel"]), 1e-6)
        return (sig_pos - mu_lin) / s_lin
    raise ValueError(
        f"Unsupported u_sig_mode {mode!r}; use 'log' or 'linear'."
    )


def encode_u_sig_numpy(
    sig_rel: np.ndarray, stats: dict[str, Any]
) -> np.ndarray:
    """Encode relative bin uncertainty ``sigma / D_ref`` in NumPy (``log`` or ``linear``)."""
    sig_pos = np.maximum(np.asarray(sig_rel, dtype=np.float64), 0.0)
    mode = str(stats.get("u_sig_mode", U_SIG_MODE_DEFAULT)).strip().lower()
    if mode == "log":
        eps_floor = float(stats.get("u_sig_log_eps", U_SIG_LOG_EPS_DEFAULT))
        mu_ln = float(stats["mu_ln_sig_rel"])
        s_ln = max(float(stats["s_ln_sig_rel"]), 1e-6)
        return (np.log(sig_pos + eps_floor) - mu_ln) / s_ln
    if mode == "linear":
        mu_lin = float(stats["mu_sig_rel"])
        s_lin = max(float(stats["s_sig_rel"]), 1e-6)
        return (sig_pos - mu_lin) / s_lin
    raise ValueError(
        f"Unsupported u_sig_mode {mode!r}; use 'log' or 'linear'."
    )


def prepare_tokens(
    wl_um: np.ndarray,
    edges_um: np.ndarray,
    y_obs: np.ndarray,
    y_err: np.ndarray,
    stats: dict[str, Any],
    *,
    d_ref: float | np.ndarray | None = None,
    sigma_d_ref: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build standardized observable input tensors on CPU.

    Transit depths remain strictly linear so noisy negative depths (``y <= 0``)
    at the faint blue end of PRISM are preserved without truncation bias.

    Parameters
    ----------
    wl_um : np.ndarray
        Wavelength centers (N,) in micrometers.
    edges_um : np.ndarray
        Bin edges (N + 1,) or lower/upper bounds (N, 2), in micrometers.
    y_obs, y_err : np.ndarray
        Transit depth fractions and instrumental uncertainties, (B, J, N).
        Two-dimensional inputs (B, N) represent one visit per batch item.
    stats : dict[str, Any]
        Normalization statistics from the checkpoint.
    d_ref, sigma_d_ref : float | np.ndarray | None
        Reference depth and its error as fractions, scalar or per batch.
        A missing uncertainty is treated as zero.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Standardized tokens (B, J, N, 4), log-reference input (B, 1), and
        relative-reference-uncertainty input (B, 1), all float32.
    """
    y_arr = np.asarray(y_obs, dtype=np.float64)
    if y_arr.ndim == 2:
        y_arr = y_arr[:, None, :]
    bsz, j_vis, n_bins = y_arr.shape

    if d_ref is None:
        d_ref_arr = np.full(
            bsz, float(stats.get("d_ref_default", D_REF_TRAPPIST1E))
        )
    else:
        d_ref_arr = np.broadcast_to(
            np.asarray(d_ref, dtype=np.float64).reshape(-1), (bsz,)
        )
    d_ref_3d = d_ref_arr.reshape(bsz, 1, 1)
    ln_d_ref = np.log(np.clip(d_ref_arr, 1e-12, None))

    if sigma_d_ref is None:
        sig_dref_arr = np.zeros(bsz, dtype=np.float64)
    else:
        sig_dref_arr = np.maximum(
            np.broadcast_to(
                np.asarray(sigma_d_ref, dtype=np.float64).reshape(-1), (bsz,)
            ),
            0.0,
        )

    lo_um, hi_um = WL_BOUNDS_UM_DEFAULT
    u_lam = (
        2.0
        * (np.log(wl_um) - math.log(lo_um))
        / (math.log(hi_um) - math.log(lo_um))
        - 1.0
    )
    edges_arr = np.asarray(edges_um, dtype=np.float64)
    dlam = (
        edges_arr[:, 1] - edges_arr[:, 0]
        if edges_arr.ndim == 2
        else np.diff(edges_arr)
    )
    v_dlam = (
        np.log(np.clip(dlam, 1e-12, None)) - float(stats["mu_ln_dlam"])
    ) / float(stats["s_ln_dlam"])

    # Keep relative depth deviation linear to preserve noisy negative points.
    r_norm = ((y_arr / d_ref_3d - 1.0) - float(stats["mu_r_lin"])) / float(
        stats["s_r_lin"]
    )
    y_err_arr = np.asarray(y_err, dtype=np.float64)
    if y_err_arr.ndim == 2 and y_err_arr.shape == (bsz, n_bins):
        y_err_arr = y_err_arr[:, None, :]
    sig_arr = np.broadcast_to(np.maximum(y_err_arr, 0.0), y_arr.shape)
    u_sig = encode_u_sig_numpy(sig_arr / d_ref_3d, stats)

    u_b = np.broadcast_to(u_lam.reshape(1, 1, n_bins), (bsz, j_vis, n_bins))
    v_b = np.broadcast_to(v_dlam.reshape(1, 1, n_bins), (bsz, j_vis, n_bins))
    tokens = np.stack([u_b, v_b, r_norm, u_sig], axis=-1).astype(np.float32)

    l_ref_norm = (
        (
            (ln_d_ref - float(stats["mu_lref"]))
            / max(float(stats["s_lref"]), 1e-6)
        )
        .reshape(bsz, 1)
        .astype(np.float32)
    )
    u_ref_norm = (
        (
            (
                sig_dref_arr / np.clip(d_ref_arr, 1e-12, None)
                - float(stats.get("mu_u_ref", 0.0))
            )
            / max(float(stats.get("s_u_ref", S_U_REF_DEFAULT)), 1e-6)
        )
        .reshape(bsz, 1)
        .astype(np.float32)
    )
    return tokens, l_ref_norm, u_ref_norm


def decode_predictions(
    f_p: torch.Tensor,
    f_eps: torch.Tensor,
    f_b: torch.Tensor,
    stats: dict[str, Any],
    d_ref: float | torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Convert standardized network outputs to transit depth, factor and offset.

    f_p, f_eps and f_b have shapes (B, 500), (B, J, 500) and (B, J).
    stats contains the checkpoint normalization and d_ref is the reference
    depth as a fraction. The returned dictionary contains p_hat, eps_hat,
    b_hat, their logarithmic or relative counterparts. Depths and offsets are
    fractions; eps_hat and b_rel_hat are dimensionless.
    """
    f_p_32 = torch.clamp(f_p.float(), -15.0, 15.0)
    f_eps_32 = torch.clamp(f_eps.float(), -15.0, 15.0)
    f_b_32 = torch.clamp(f_b.float(), -10.0, 10.0)

    if d_ref is None:
        d_ref_val = float(stats.get("d_ref_default", D_REF_TRAPPIST1E))
        d_ref_t = f_p_32.new_full((f_p_32.shape[0], 1), d_ref_val)
    elif isinstance(d_ref, torch.Tensor):
        d_ref_t = d_ref.float().reshape(-1, 1).to(f_p_32.device)
    else:
        d_ref_t = f_p_32.new_full((f_p_32.shape[0], 1), float(d_ref))

    ln_d_ref = torch.log(torch.clamp(d_ref_t, min=1e-12))
    mu_p_rel = float(stats["mu_ln_p_rel"])
    s_p_rel = float(stats["s_ln_p_rel"])
    mu_eps = float(stats["mu_ln_eps"])
    s_eps = float(stats["s_ln_eps"])
    s_b_rel = float(stats.get("s_b_rel", 0.02))

    ln_p_hat = ln_d_ref + mu_p_rel + s_p_rel * f_p_32
    ln_eps_hat = mu_eps + s_eps * f_eps_32

    p_hat = torch.exp(ln_p_hat)
    eps_hat = torch.exp(ln_eps_hat)
    b_rel_hat = s_b_rel * f_b_32
    b_hat = d_ref_t * b_rel_hat

    return {
        "ln_p_hat": ln_p_hat,
        "ln_eps_hat": ln_eps_hat,
        "p_hat": p_hat,
        "eps_hat": eps_hat,
        "b_rel_hat": b_rel_hat,
        "b_hat": b_hat,
    }


def enable_mc_dropout_only(model: GENNIENet) -> None:
    """Keep encoders deterministic while enabling dropout inside the three decoders."""
    model.eval()
    for dec_module in (model.decoder_p, model.decoder_eps, model.decoder_b):
        for sub in dec_module.modules():
            if isinstance(sub, _ResidualDecoderBlock):
                sub.drop.train(True)
            elif isinstance(sub, nn.Dropout) and dec_module is model.decoder_b:
                sub.train(True)


def load_gennie_model(
    ckpt_path: Path | str,
    device: torch.device | str | None = None,
) -> tuple[GENNIENet, dict[str, Any], dict[str, Any]]:
    """Load a frozen GENNIE checkpoint strictly in evaluation mode."""
    dev = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(
            f"GENNIE checkpoint not found: {path}. "
            "Run `python scripts/download_weights.py` or set GENNIE_MODEL_PATH."
        )
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = {
        k: v
        for k, v in ck["model_config"].items()
        if k not in ("use_dref_uncertainty_input", "wl_feat_dim")
    }
    model = GENNIENet(**cfg).to(dev)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model, dict(ck["stats"]), ck


@torch.no_grad()
def predict_with_uncertainty(
    model: GENNIENet,
    tokens: torch.Tensor,
    l_ref: torch.Tensor,
    y_obs: torch.Tensor,
    y_err: torch.Tensor,
    stats: dict[str, Any],
    *,
    u_ref: torch.Tensor | None = None,
    d_ref: torch.Tensor | float | None = None,
    sigma_d_ref: torch.Tensor | float | None = None,
    rebin_matrix: torch.Tensor | None = None,
    n_mc_epistemic: int = 30,
    n_mc_aleatoric: int = 20,
    propagate_dref_uncertainty: bool = True,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Run deterministic inference plus epistemic and aleatoric uncertainty propagation.

    Epistemic variance is sampled via MC Dropout (``p = 0.40``) in the decoder
    heads on fixed inputs. Aleatoric variance perturbs both observed depths
    ``y_obs`` and catalog reference depth ``D_ref`` (recomputing ``u_sig`` in
    the configured mode) with dropout disabled. Components are combined in
    quadrature into marginal per-bin error bars ``sigma_c_tot``.

    Parameters
    ----------
    model : GENNIENet
        Frozen network. Its device determines where inference runs.
    tokens : torch.Tensor
        Standardized inputs, shape (B, J, N, 4).
    l_ref, u_ref : torch.Tensor
        Standardized reference-depth inputs, shape (B, 1); u_ref is optional.
    y_obs, y_err : torch.Tensor
        Observed depth and instrumental error as fractions, (B, J, N).
    stats : dict[str, Any]
        Normalization statistics from the checkpoint.
    d_ref, sigma_d_ref : torch.Tensor | float | None
        Reference depth and 1-sigma uncertainty as fractions.
    rebin_matrix : torch.Tensor | None
        Projection from the fine grid to observed bins, shape (N, 500).
        If omitted, the stellar factor stays on the fine grid.
    n_mc_epistemic, n_mc_aleatoric : int
        Dropout and input-perturbation sample counts. Counts of one or less
        produce a zero sampled component.
    propagate_dref_uncertainty : bool
        Include reference-depth perturbations in the input samples.
    seed : int
        Random seed used for sampling.

    Returns
    -------
    dict[str, torch.Tensor]
        Corrected depths and marginal errors, stellar factors, offsets and
        auxiliary planetary reconstruction. Depths and offsets are fractions.
    """
    dev = next(model.parameters()).device
    model.eval()
    x = tokens.float().to(dev)
    l_ref_t = l_ref.float().to(dev)
    bsz, j_vis, n_bins, _ = x.shape

    if d_ref is None:
        d_ref_val = float(stats.get("d_ref_default", D_REF_TRAPPIST1E))
        d_ref_t = x.new_full((bsz, 1), d_ref_val)
    elif isinstance(d_ref, torch.Tensor):
        d_ref_t = d_ref.float().reshape(bsz, 1).to(dev)
    else:
        d_ref_t = x.new_full((bsz, 1), float(d_ref))

    if sigma_d_ref is None:
        sig_dref_t = torch.zeros_like(d_ref_t)
    elif isinstance(sigma_d_ref, torch.Tensor):
        sig_dref_t = torch.clamp(
            sigma_d_ref.float().reshape(bsz, 1).to(dev), min=0.0
        )
    else:
        sig_dref_t = x.new_full((bsz, 1), max(float(sigma_d_ref), 0.0))

    mu_u_ref = float(stats.get("mu_u_ref", MU_U_REF_DEFAULT))
    s_u_ref = max(float(stats.get("s_u_ref", S_U_REF_DEFAULT)), 1e-6)
    if u_ref is None:
        u_ref_t = (
            (sig_dref_t / torch.clamp(d_ref_t, min=1e-12)) - mu_u_ref
        ) / s_u_ref
    else:
        u_ref_t = u_ref.float().reshape(bsz, 1).to(dev)

    y_t = y_obs.float().to(dev)
    err_t = torch.clamp(y_err.float().to(dev), min=0.0).expand(
        bsz, j_vis, n_bins
    )
    rebin_w = (
        rebin_matrix.float().to(dev) if rebin_matrix is not None else None
    )

    def _project_eff(
        p_500: torch.Tensor, eps_500: torch.Tensor
    ) -> torch.Tensor:
        """Project the stellar factor when observed-bin weights are supplied."""
        if rebin_w is None:
            return eps_500
        return project_effective_factor_torch(p_500, eps_500, rebin_w)

    # 1) Central deterministic forward pass.
    out_c = model(x, l_ref_t, u_ref_t)
    dec_c = decode_predictions(
        out_c["f_p"], out_c["f_eps"], out_c["f_b"], stats, d_ref_t
    )
    p_hat = dec_c["p_hat"]
    eps_hat = dec_c["eps_hat"]
    b_hat = dec_c["b_hat"]
    eps_eff = _project_eff(p_hat, eps_hat)
    # Guard denominator against numerical zero while leaving noisy negative depths intact.
    c_nat = (y_t - b_hat.unsqueeze(-1)) / torch.clamp(eps_eff, min=1e-12)

    # 2) Epistemic uncertainty (decoder MC Dropout on fixed observables).
    torch.manual_seed(int(seed))
    if n_mc_epistemic > 1:
        enable_mc_dropout_only(model)
        p_epi_list, eps_epi_list, eff_epi_list, b_epi_list = [], [], [], []
        for _ in range(int(n_mc_epistemic)):
            o_m = model(x, l_ref_t, u_ref_t)
            d_m = decode_predictions(
                o_m["f_p"], o_m["f_eps"], o_m["f_b"], stats, d_ref_t
            )
            p_epi_list.append(d_m["p_hat"])
            eps_epi_list.append(d_m["eps_hat"])
            eff_epi_list.append(_project_eff(d_m["p_hat"], d_m["eps_hat"]))
            b_epi_list.append(d_m["b_hat"])
        model.eval()
        sigma_p_epi = torch.stack(p_epi_list, dim=0).std(dim=0, unbiased=False)
        sigma_eps_epi = torch.stack(eps_epi_list, dim=0).std(
            dim=0, unbiased=False
        )
        sigma_eff_epi = torch.stack(eff_epi_list, dim=0).std(
            dim=0, unbiased=False
        )
        sigma_b_epi = torch.stack(b_epi_list, dim=0).std(dim=0, unbiased=False)
    else:
        sigma_p_epi = torch.zeros_like(p_hat)
        sigma_eps_epi = torch.zeros_like(eps_hat)
        sigma_eff_epi = torch.zeros_like(eps_eff)
        sigma_b_epi = torch.zeros_like(b_hat)

    # 3) Aleatoric uncertainty (joint flux and catalog-depth perturbations).
    model.eval()
    s_r_lin = max(float(stats["s_r_lin"]), 1e-6)
    mu_r_lin = float(stats["mu_r_lin"])
    mu_lref = float(stats["mu_lref"])
    s_lref = max(float(stats["s_lref"]), 1e-6)
    has_y_err = float(err_t.max().item()) > 0.0
    has_dref_err = (
        bool(propagate_dref_uncertainty)
        and float(sig_dref_t.max().item()) > 0.0
    )

    if n_mc_aleatoric > 1 and (has_y_err or has_dref_err):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 777)
        p_ale_list, eps_ale_list, eff_ale_list, b_ale_list = [], [], [], []
        for _ in range(int(n_mc_aleatoric)):
            if has_y_err:
                z_y = torch.randn(
                    y_t.shape, generator=gen, device=dev, dtype=torch.float32
                )
                y_pert = y_t + z_y * err_t
            else:
                y_pert = y_t

            if has_dref_err:
                z_d = torch.randn(
                    d_ref_t.shape,
                    generator=gen,
                    device=dev,
                    dtype=torch.float32,
                )
                z_d = torch.clamp(z_d, min=-3.0, max=3.0)
                d_ref_u = torch.clamp(d_ref_t + z_d * sig_dref_t, min=1e-6)
                l_ref_u = (torch.log(d_ref_u) - mu_lref) / s_lref
                u_ref_u = ((sig_dref_t / d_ref_u) - mu_u_ref) / s_u_ref
            else:
                d_ref_u = d_ref_t
                l_ref_u = l_ref_t
                u_ref_u = u_ref_t

            d_ref_u3d = d_ref_u.view(bsz, 1, 1)
            x_pert = x.clone()
            x_pert[..., 2] = ((y_pert / d_ref_u3d - 1.0) - mu_r_lin) / s_r_lin
            if has_dref_err:
                x_pert[..., 3] = encode_u_sig_torch(err_t / d_ref_u3d, stats)

            o_u = model(x_pert, l_ref_u, u_ref_u)
            d_u = decode_predictions(
                o_u["f_p"], o_u["f_eps"], o_u["f_b"], stats, d_ref_u
            )
            p_ale_list.append(d_u["p_hat"])
            eps_ale_list.append(d_u["eps_hat"])
            eff_ale_list.append(_project_eff(d_u["p_hat"], d_u["eps_hat"]))
            b_ale_list.append(d_u["b_hat"])
        sigma_p_ale = torch.stack(p_ale_list, dim=0).std(dim=0, unbiased=False)
        sigma_eps_ale = torch.stack(eps_ale_list, dim=0).std(
            dim=0, unbiased=False
        )
        sigma_eff_ale = torch.stack(eff_ale_list, dim=0).std(
            dim=0, unbiased=False
        )
        sigma_b_ale = torch.stack(b_ale_list, dim=0).std(dim=0, unbiased=False)
    else:
        sigma_p_ale = torch.zeros_like(p_hat)
        sigma_eps_ale = torch.zeros_like(eps_hat)
        sigma_eff_ale = torch.zeros_like(eps_eff)
        sigma_b_ale = torch.zeros_like(b_hat)

    # 4) Quadrature combination into native-bin corrected spectrum C.
    sigma_p_tot = torch.sqrt(sigma_p_epi.square() + sigma_p_ale.square())
    sigma_eps_tot = torch.sqrt(sigma_eps_epi.square() + sigma_eps_ale.square())
    sigma_eff_tot = torch.sqrt(sigma_eff_epi.square() + sigma_eff_ale.square())
    sigma_b_tot = torch.sqrt(sigma_b_epi.square() + sigma_b_ale.square())

    eps_safe = torch.clamp(eps_eff, min=1e-12)
    sigma_c_inst = err_t / eps_safe
    sigma_c_tot = (
        torch.sqrt(
            err_t.square()
            + (c_nat * sigma_eff_tot).square()
            + sigma_b_tot.unsqueeze(-1).square()
        )
        / eps_safe
    )

    return {
        "p_hat_500": p_hat,
        "eps_hat_500": eps_hat,
        "eps_eff_n": eps_eff,
        "b_hat": b_hat,
        "c_nativo": c_nat,
        "sigma_p_epi_500": sigma_p_epi,
        "sigma_p_ale_500": sigma_p_ale,
        "sigma_p_tot_500": sigma_p_tot,
        "sigma_eps_epi_500": sigma_eps_epi,
        "sigma_eps_ale_500": sigma_eps_ale,
        "sigma_eps_tot_500": sigma_eps_tot,
        "sigma_eps_epi_n": sigma_eff_epi,
        "sigma_eps_ale_n": sigma_eff_ale,
        "sigma_eps_tot_n": sigma_eff_tot,
        "sigma_b_epi": sigma_b_epi,
        "sigma_b_ale": sigma_b_ale,
        "sigma_b_tot": sigma_b_tot,
        "sigma_c_inst": sigma_c_inst,
        "sigma_c_tot": sigma_c_tot,
    }
