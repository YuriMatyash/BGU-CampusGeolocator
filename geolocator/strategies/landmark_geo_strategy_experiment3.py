"""Multi-Landmark High-Frequency Geometric Attention strategy for campus geolocation.

Strictly uses ONLY the RGB input image and `(latitude, longitude)` `(x, y)` targets
(zero camera heading/angle metadata, zero gallery retrieval, zero contrastive view
collapsing across different viewing directions at the same `(x, y)` spot).

Core architectural components:
1. High-resolution 4:3 portrait input (default 448x336, divisible by 14 and 16) with
   occlusion-robust (`RandomErasing`) and illumination-robust (`ColorJitter` +
   `RandomGrayscale`) augmentations, without geometry-breaking horizontal flips.
2. Explicit local-contrast-normalized High-Frequency Detail Branch (Sobel + Laplacian
   with avg+max patch pooling) providing illumination-invariant structural features
   and an attention prior toward detail-rich landmarks over flat sky/walls/asphalt.
3. Spatial backbone (`vit_small_patch14_reg4_dinov2` by default) preserving the full
   2D patch grid instead of collapsing geometry via global average pooling.
4. Multi-Landmark Spatial Attention (`M` learnable landmark slots + spatial diversity
   regularization) extracting both visual identity AND explicit 2D camera-plane
   perspective geometry `(mu_u, mu_v, sigma_u, sigma_v, cov_uv, hf_salience)` for
   distance/bearing triangulation via a 2-layer Transformer encoder.
5. Coarse-to-Fine Walkable Campus Prototypes (deterministic K-Means++ over occupied
   `(x, y)` training cells) + bounded local metric offsets `(dx, dy)`, allowing
   completely different viewing angles at the same `(x, y)` location to map naturally
   to the same physical coordinate, decoded via non-averaging local spatial consensus.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from geolocator.strategies import Strategy, register_strategy
from geolocator.strategies.utils import (
    EARTH_RADIUS_M,
    amp_autocast,
    build_spatial_train_sampler,
    make_grad_scaler,
    random_split_df,
    spatial_group_split,
)


# ==================== Clustering Helper (Pure (x, y) NumPy) ====================

def fit_walkable_prototypes_m(
    offsets_m: np.ndarray,
    num_prototypes: int = 36,
    dedup_cell_m: float = 5.0,
    seed: int = 42,
    n_iters: int = 35,
) -> np.ndarray:
    """Fit deterministic K-Means++ prototypes over occupied `(north_m, east_m)` cells.

    Clustering unique cell centroids (rather than raw image rows) places prototypes
    uniformly across walkable campus pathways without multi-shot burst bias.
    """
    if len(offsets_m) == 0:
        return np.zeros((1, 2), dtype=np.float32)

    cell = max(float(dedup_cell_m), 1.0)
    grid_keys = np.floor(offsets_m / cell).astype(np.int64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, key in enumerate(map(tuple, grid_keys.tolist())):
        buckets.setdefault(key, []).append(idx)

    points = np.stack(
        [offsets_m[idxs].mean(axis=0) for idxs in buckets.values()],
        axis=0,
    ).astype(np.float64)

    k = max(1, min(int(num_prototypes), len(points)))
    if k == len(points):
        return points.astype(np.float32)

    rng = np.random.default_rng(seed)
    centers = np.empty((k, 2), dtype=np.float64)
    med = np.median(points, axis=0)
    first_idx = int(np.argmin(np.sum((points - med) ** 2, axis=1)))
    centers[0] = points[first_idx]

    min_sq_dist = np.sum((points - centers[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        total = float(np.sum(min_sq_dist))
        if total <= 1e-12:
            pick = int(rng.integers(0, len(points)))
        else:
            probs = min_sq_dist / total
            pick = int(rng.choice(len(points), p=probs))
        centers[c_idx] = points[pick]
        sq_dist_new = np.sum((points - centers[c_idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, sq_dist_new)

    for _ in range(n_iters):
        dists_sq = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        assign = np.argmin(dists_sq, axis=1)
        new_centers = centers.copy()
        for c_idx in range(k):
            mask = assign == c_idx
            if np.any(mask):
                new_centers[c_idx] = points[mask].mean(axis=0)
        if np.allclose(new_centers, centers, atol=1e-4):
            centers = new_centers
            break
        centers = new_centers

    # Sort prototypes West-to-East then South-to-North for interpretability
    order = np.lexsort((centers[:, 0], centers[:, 1]))
    return centers[order].astype(np.float32)


# ==================== Neural Modules ====================

class HighFreqSalienceModule(nn.Module):
    """Extracts illumination-invariant high-frequency edge/texture maps in FP32."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0
        laplace = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]) / 4.0
        kernels = torch.stack([sobel_x, sobel_y, laplace], dim=0).unsqueeze(1)  # (3, 1, 3, 3)
        self.register_buffer("kernels", kernels)
        self.register_buffer("imnet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imnet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 4 raw HF channels x (avg_pool + max_pool) = 8 patch-aligned channels
        self.encoder = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, hidden_dim, kernel_size=1),
        )
        self.salience_head = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.feat_gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor, target_hw: tuple[int, int]):
        device_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x32 = x.float()
            rgb = (x32 * self.imnet_std + self.imnet_mean).clamp(0.0, 1.0)
            lum = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

            resp = F.conv2d(lum, self.kernels, padding=1)
            gx, gy, lap = resp[:, 0:1], resp[:, 1:2], resp[:, 2:3]
            grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
            lap_abs = lap.abs()

            # Local Contrast Normalization (15x15 window) for Day/Night invariance
            mean_l = F.avg_pool2d(lum, kernel_size=15, stride=1, padding=7)
            mean_l2 = F.avg_pool2d(lum * lum, kernel_size=15, stride=1, padding=7)
            local_std = torch.sqrt((mean_l2 - mean_l * mean_l).clamp(min=0.0) + 1e-6) + 0.035

            hf_norm = (grad_mag + 0.5 * lap_abs) / local_std
            gx_norm = gx.abs() / local_std
            gy_norm = gy.abs() / local_std
            hf_stack = torch.cat([hf_norm, grad_mag * 4.0, gx_norm, gy_norm], dim=1)

            avg_p = F.adaptive_avg_pool2d(hf_stack, target_hw)
            max_p = F.adaptive_max_pool2d(hf_stack, target_hw)
            patch_hf = torch.cat([avg_p, max_p], dim=1)  # (B, 8, Hp, Wp)

            hf_feat = self.encoder(patch_hf)
            raw_sal = self.salience_head(patch_hf) + 0.5 * avg_p[:, 0:1]
            # Per-image spatial standardization keeps attention bias scale stable
            sal_mean = raw_sal.mean(dim=(-2, -1), keepdim=True)
            sal_std = raw_sal.std(dim=(-2, -1), keepdim=True, unbiased=False) + 1e-5
            hf_bias = ((raw_sal - sal_mean) / sal_std).clamp(-3.0, 3.0)
            hf_energy = avg_p[:, 0:1]

        return (self.feat_gate * hf_feat).to(x.dtype), hf_bias, hf_energy


class GeMPool2d(nn.Module):
    """Generalized Mean Pooling conducted safely in FP32."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * float(p))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.float().clamp(1.0, 6.0)
        x32 = F.relu(x.float()).clamp(min=self.eps)
        return x32.pow(p).mean(dim=(-2, -1)).pow(1.0 / p)


class PosEncoding2D(nn.Module):
    """2D Fourier image-plane positional encoding over `(u, v) in [-1, 1]^2`."""

    def __init__(self, hidden_dim: int, num_bands: int = 4):
        super().__init__()
        freqs = (2.0 ** torch.arange(num_bands, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs)
        in_dim = 2 + 4 * num_bands
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, uv_grid: torch.Tensor) -> torch.Tensor:
        scaled = uv_grid.unsqueeze(-1) * self.freqs  # (N, 2, B)
        sin_feat = torch.sin(scaled).reshape(uv_grid.shape[0], -1)
        cos_feat = torch.cos(scaled).reshape(uv_grid.shape[0], -1)
        raw = torch.cat([uv_grid, sin_feat, cos_feat], dim=-1)
        return self.proj(raw)


class MultiLandmarkSpatialAttention(nn.Module):
    """Extracts M distinct landmark slots with explicit 2D perspective & scale readout."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_landmarks: int = 6,
        use_hf_prior: bool = True,
        use_geom_readout: bool = True,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_landmarks = int(num_landmarks)
        self.use_hf_prior = bool(use_hf_prior)
        self.use_geom_readout = bool(use_geom_readout)

        queries = torch.empty(self.num_landmarks, self.hidden_dim)
        nn.init.orthogonal_(queries)
        self.queries = nn.Parameter(queries)

        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.pos_enc = PosEncoding2D(self.hidden_dim)

        # Positive learnable preference toward high-frequency rich patches per landmark slot
        self.hf_alpha = nn.Parameter(torch.full((1, self.num_landmarks, 1), 0.35))

        if self.use_geom_readout:
            # (mu_u, mu_v, sigma_u, sigma_v, cov_uv, hf_salience) -> hidden_dim
            self.geom_mlp = nn.Sequential(
                nn.Linear(6, self.hidden_dim // 2),
                nn.GELU(),
                nn.Linear(self.hidden_dim // 2, self.hidden_dim),
            )
        self.out_norm = nn.LayerNorm(self.hidden_dim)

    @staticmethod
    def _make_uv_grid(hp: int, wp: int, device: torch.device) -> torch.Tensor:
        v = torch.linspace(-1.0, 1.0, steps=hp, device=device, dtype=torch.float32)
        u = torch.linspace(-1.0, 1.0, steps=wp, device=device, dtype=torch.float32)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        return torch.stack([uu.reshape(-1), vv.reshape(-1)], dim=-1)  # (N, 2)

    def forward(
        self,
        feat_map: torch.Tensor,
        hf_bias: torch.Tensor | None = None,
        hf_energy: torch.Tensor | None = None,
    ):
        b, _, hp, wp = feat_map.shape
        n = hp * wp
        uv = self._make_uv_grid(hp, wp, feat_map.device)  # (N, 2)

        tokens = feat_map.flatten(2).transpose(1, 2).float()  # (B, N, D) in FP32
        pos = self.pos_enc(uv).unsqueeze(0)  # (1, N, D)

        q = self.q_proj(self.queries.float()).unsqueeze(0).expand(b, -1, -1)  # (B, M, D)
        k = self.k_proj(tokens + pos)  # (B, N, D)
        v = self.v_proj(tokens) + 0.25 * pos  # (B, N, D)

        scale = 1.0 / math.sqrt(self.hidden_dim)
        logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, M, N)

        if self.use_hf_prior and hf_bias is not None:
            hf_flat = hf_bias.float().flatten(1).unsqueeze(1)  # (B, 1, N)
            logits = logits + F.softplus(self.hf_alpha.float()) * hf_flat

        attn = F.softmax(logits, dim=-1)  # (B, M, N)
        vis_slots = torch.matmul(attn, v)  # (B, M, D)

        # Explicit 2D image-plane position & apparent scale/distance readout
        u_coord = uv[:, 0].view(1, 1, n)
        v_coord = uv[:, 1].view(1, 1, n)
        mu_u = (attn * u_coord).sum(dim=-1)
        mu_v = (attn * v_coord).sum(dim=-1)
        du = u_coord - mu_u.unsqueeze(-1)
        dv = v_coord - mu_v.unsqueeze(-1)
        sig_u = torch.sqrt((attn * du * du).sum(dim=-1) + 1e-4)
        sig_v = torch.sqrt((attn * dv * dv).sum(dim=-1) + 1e-4)
        cov_uv = (attn * du * dv).sum(dim=-1) / (sig_u * sig_v + 1e-4)

        if hf_energy is not None:
            hf_e_flat = hf_energy.float().flatten(1).unsqueeze(1)
            sal = (attn * hf_e_flat).sum(dim=-1)
        else:
            sal = torch.zeros_like(mu_u)

        geom = torch.stack([mu_u, mu_v, sig_u, sig_v, cov_uv, sal], dim=-1)  # (B, M, 6)
        if self.use_geom_readout:
            slots = self.out_norm(vis_slots + self.geom_mlp(geom))
        else:
            slots = self.out_norm(vis_slots)

        return slots, attn, geom


class LandmarkGeoNet(nn.Module):
    """End-to-end Multi-Landmark High-Frequency Geometric Triangulation Network."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_reg4_dinov2",
        pretrained: bool = True,
        hidden_dim: int = 256,
        num_landmarks: int = 6,
        use_hf_branch: bool = True,
        use_geom_readout: bool = True,
        head_mode: str = "prototypes",
        num_prototypes: int = 36,
        max_offset_m: float = 30.0,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.hidden_dim = int(hidden_dim)
        self.num_landmarks = int(num_landmarks)
        self.use_hf_branch = bool(use_hf_branch)
        self.use_geom_readout = bool(use_geom_readout)
        self.head_mode = str(head_mode)
        self.num_prototypes = int(num_prototypes)
        self.max_offset_m = float(max_offset_m)

        try:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                dynamic_img_size=True,
            )
        except TypeError:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
            )

        in_ch = int(self.backbone.num_features)
        self.patch_size = self._detect_patch_size()

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(in_ch, self.hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, self.hidden_dim),
            nn.GELU(),
        )
        self.hf_module = HighFreqSalienceModule(self.hidden_dim) if self.use_hf_branch else None
        self.gem_pool = GeMPool2d(p=3.0)
        self.gem_norm = nn.LayerNorm(self.hidden_dim)

        self.landmark_attn = MultiLandmarkSpatialAttention(
            hidden_dim=self.hidden_dim,
            num_landmarks=self.num_landmarks,
            use_hf_prior=self.use_hf_branch,
            use_geom_readout=self.use_geom_readout,
        )

        # Relational triangulation across [global_GeM_token, landmark_1, ..., landmark_M]
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=8,
            dim_feedforward=self.hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.triangulator = nn.TransformerEncoder(
            enc_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.slot_gate = nn.Linear(self.hidden_dim, 1)

        joint_dim = self.hidden_dim * 2
        self.joint_norm = nn.LayerNorm(joint_dim)

        # Non-linear multi-view heads: allow arbitrary 360-degree viewing directions
        # (which look completely different visually) to map to the same physical (x, y)
        if self.head_mode == "prototypes":
            self.proto_cls_head = nn.Sequential(
                nn.Linear(joint_dim, joint_dim),
                nn.LayerNorm(joint_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(joint_dim, self.num_prototypes),
            )
            self.proto_offset_head = nn.Sequential(
                nn.Linear(joint_dim, joint_dim),
                nn.LayerNorm(joint_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(joint_dim, self.num_prototypes * 2),
            )
        elif self.head_mode == "direct":
            self.direct_head = nn.Sequential(
                nn.Linear(joint_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 2),
            )
        else:
            raise ValueError(f"Unsupported head_mode={self.head_mode!r}; expected 'prototypes' or 'direct'.")

    def _detect_patch_size(self) -> tuple[int, int]:
        pe = getattr(self.backbone, "patch_embed", None)
        if pe is not None and hasattr(pe, "patch_size"):
            ps = pe.patch_size
            return (int(ps[0]), int(ps[1])) if isinstance(ps, (tuple, list)) else (int(ps), int(ps))
        return (16, 16)

    def _extract_spatial_map(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        if feat.ndim == 4:
            if feat.shape[1] == self.backbone.num_features:
                return feat
            if feat.shape[-1] == self.backbone.num_features:
                return feat.permute(0, 3, 1, 2).contiguous()
        if feat.ndim == 3:
            n_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
            patch_tokens = feat[:, n_prefix:, :]
            hp = x.shape[-2] // self.patch_size[0]
            wp = x.shape[-1] // self.patch_size[1]
            if hp * wp != patch_tokens.shape[1]:
                side = int(round(math.sqrt(patch_tokens.shape[1])))
                hp, wp = side, patch_tokens.shape[1] // max(side, 1)
            return patch_tokens.transpose(1, 2).reshape(x.shape[0], -1, hp, wp).contiguous()
        raise RuntimeError(f"Unexpected backbone feature shape: {tuple(feat.shape)}")

    def freeze_backbone_layers(self, unfreeze_blocks: int = 4):
        """Freeze early pretrained layers and unfreeze only the top `unfreeze_blocks`."""
        if unfreeze_blocks < 0:
            for p in self.backbone.parameters():
                p.requires_grad = True
            return

        for p in self.backbone.parameters():
            p.requires_grad = False

        if unfreeze_blocks == 0:
            return

        if hasattr(self.backbone, "blocks"):
            blocks = list(self.backbone.blocks)
            for blk in blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for norm_attr in ("norm", "fc_norm"):
                norm_mod = getattr(self.backbone, norm_attr, None)
                if norm_mod is not None:
                    for p in norm_mod.parameters():
                        p.requires_grad = True
        elif hasattr(self.backbone, "stages"):
            stages = list(self.backbone.stages)
            for stg in stages[-unfreeze_blocks:]:
                for p in stg.parameters():
                    p.requires_grad = True
            head_norm = getattr(self.backbone, "norm", None)
            if head_norm is not None:
                for p in head_norm.parameters():
                    p.requires_grad = True
        else:
            layer_names = [n for n in ("layer1", "layer2", "layer3", "layer4") if hasattr(self.backbone, n)]
            if layer_names:
                for name in layer_names[-unfreeze_blocks:]:
                    for p in getattr(self.backbone, name).parameters():
                        p.requires_grad = True
            else:
                for p in self.backbone.parameters():
                    p.requires_grad = True

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> dict:
        raw_map = self._extract_spatial_map(x)
        spatial = self.spatial_proj(raw_map)
        hp, wp = spatial.shape[-2], spatial.shape[-1]

        if self.hf_module is not None:
            hf_feat, hf_bias, hf_energy = self.hf_module(x, (hp, wp))
            spatial = spatial + hf_feat
        else:
            hf_bias, hf_energy = None, None

        # Triangulation in FP32 for numerical stability under AMP
        device_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            gem_tok = self.gem_norm(self.gem_pool(spatial)).unsqueeze(1)  # (B, 1, D)
            slots, attn, geom = self.landmark_attn(spatial, hf_bias=hf_bias, hf_energy=hf_energy)
            seq = torch.cat([gem_tok, slots], dim=1)  # (B, 1 + M, D)
            tri = self.triangulator(seq)

            global_out = tri[:, 0, :]
            land_tokens = tri[:, 1:, :]
            slot_weights = F.softmax(self.slot_gate(land_tokens).squeeze(-1), dim=-1)  # (B, M)
            land_out = (land_tokens * slot_weights.unsqueeze(-1)).sum(dim=1)
            joint = self.joint_norm(torch.cat([global_out, land_out], dim=-1))  # (B, 2D)

            out = {"attn": attn}
            if self.head_mode == "prototypes":
                out["proto_logits"] = self.proto_cls_head(joint)
                raw_off = self.proto_offset_head(joint).view(-1, self.num_prototypes, 2)
                out["proto_offsets_m"] = self.max_offset_m * torch.tanh(raw_off)
            else:
                out["direct_norm_xy"] = self.direct_head(joint)

            if return_attention:
                out["attn_grid"] = attn.view(-1, self.num_landmarks, hp, wp)
                out["geom"] = geom
                out["slot_weights"] = slot_weights
                if hf_energy is not None:
                    out["hf_map"] = hf_energy

        return out


# ==================== Strategy Registration ====================

@register_strategy("LandmarkGeo")
@register_strategy("LandmarkGeo_experiment3")
class LandmarkGeoStrategy(Strategy):
    """Multi-Landmark High-Frequency Spatial Attention + Walkable `(x, y)` Prototypes."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_reg4_dinov2",
        pretrained: bool = True,
        image_size: int = 336,
        portrait_4_3: bool = True,
        unfreeze_blocks: int = 4,
        hidden_dim: int = 256,
        num_landmarks: int = 6,
        use_hf_branch: bool = True,
        use_geom_readout: bool = True,
        head_mode: str = "prototypes",
        num_prototypes: int = 36,
        proto_sigma_m: float = 10.0,
        max_offset_m: float = 30.0,
        local_radius_m: float = 22.0,
        dropout: float = 0.25,
        lambda_div: float = 0.05,
        random_erasing_p: float = 0.35,
        grayscale_p: float = 0.15,
        lr: float = 2.5e-4,
        backbone_lr_mult: float = 0.12,
        weight_decay: float = 5e-4,
        warmup_epochs: int = 2,
        grad_clip_norm: float = 1.0,
        val_ratio: float = 0.15,
        val_seed: int = 42,
        split_mode: str = "spatial",
        split_cell_m: float = 5.0,
        val_per_cell: int = 5,
        balance_train_spots: bool = True,
        max_train_per_cell: float = 8.0,
        use_amp: bool = True,
        **kwargs,
    ):
        self.backbone_name = str(backbone_name)
        self.pretrained = bool(pretrained)
        self.image_size = int(image_size)
        self.portrait_4_3 = bool(portrait_4_3)
        self.unfreeze_blocks = int(unfreeze_blocks)
        self.hidden_dim = int(hidden_dim)
        self.num_landmarks = int(num_landmarks)
        self.use_hf_branch = bool(use_hf_branch)
        self.use_geom_readout = bool(use_geom_readout)
        self.head_mode = str(head_mode)
        self.num_prototypes = int(num_prototypes)
        self.proto_sigma_m = float(proto_sigma_m)
        self.max_offset_m = float(max_offset_m)
        self.local_radius_m = float(local_radius_m)
        self.dropout = float(dropout)
        self.lambda_div = float(lambda_div)
        self.random_erasing_p = float(random_erasing_p)
        self.grayscale_p = float(grayscale_p)
        self.lr = float(lr)
        self.backbone_lr_mult = float(backbone_lr_mult)
        self.weight_decay = float(weight_decay)
        self.warmup_epochs = int(warmup_epochs)
        self.grad_clip_norm = float(grad_clip_norm)
        self.val_ratio = float(val_ratio)
        self.val_seed = int(val_seed)
        self.split_mode = str(split_mode)
        self.split_cell_m = float(split_cell_m)
        self.val_per_cell = int(val_per_cell)
        self.balance_train_spots = bool(balance_train_spots)
        self.max_train_per_cell = float(max_train_per_cell)
        self.use_amp = bool(use_amp)
        self.total_epochs = 25
        self.kwargs = kwargs

        # Fitted in fit_metadata() strictly from `(latitude, longitude)` `(x, y)`
        self.origin_latlon: np.ndarray | None = None
        self.meters_per_deg: np.ndarray | None = None
        self.meter_scale: float | None = None
        self.prototypes_m: np.ndarray | None = None

        # Initialized in configure()
        self.model: LandmarkGeoNet | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler = None
        self.scaler = None

    def _stride_divisor(self) -> int:
        if "patch14" in self.backbone_name:
            return 14
        if "patch16" in self.backbone_name:
            return 16
        return 16

    def _input_hw(self) -> tuple[int, int]:
        div = self._stride_divisor()
        w = max(div, int(round(self.image_size / div)) * div)
        raw_h = w * (4.0 / 3.0) if self.portrait_4_3 else float(w)
        h = max(div, int(round(raw_h / div)) * div)
        return h, w

    # ==================== Data Splits & (x, y) Metadata ====================

    def split_train_val(self, train_df):
        if self.split_mode == "random":
            return random_split_df(train_df, val_ratio=self.val_ratio, seed=self.val_seed)
        # Drop any non-(x, y) EXIF columns before calling spatial_group_split so
        # even validation sampling depends strictly on (latitude, longitude) + seed!
        xy_only = train_df.drop(columns=["GPSImgDirection"], errors="ignore")
        tr_sub, va_sub = spatial_group_split(
            xy_only,
            val_ratio=self.val_ratio,
            seed=self.val_seed,
            cell_size_m=self.split_cell_m,
            val_per_cell=self.val_per_cell,
        )
        return tr_sub, va_sub

    def build_train_sampler(self, train_df):
        if not self.balance_train_spots or len(train_df) < 2:
            return None
        return build_spatial_train_sampler(
            train_df,
            cell_size_m=self.split_cell_m,
            max_effective_per_cell=self.max_train_per_cell,
        )

    def _latlon_to_meters(self, coords_latlon: np.ndarray) -> np.ndarray:
        return (coords_latlon - self.origin_latlon) * self.meters_per_deg

    def _meters_to_latlon(self, offsets_m: np.ndarray) -> np.ndarray:
        return self.origin_latlon + (offsets_m / self.meters_per_deg)

    def fit_metadata(self, train_df: pd.DataFrame):
        coords = train_df[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        self.origin_latlon = coords.mean(axis=0)
        lat0_rad = np.radians(float(self.origin_latlon[0]))
        deg_to_m_lat = EARTH_RADIUS_M * (np.pi / 180.0)
        deg_to_m_lon = deg_to_m_lat * float(np.cos(lat0_rad))
        self.meters_per_deg = np.array([deg_to_m_lat, deg_to_m_lon], dtype=np.float64)

        offsets_m = self._latlon_to_meters(coords)
        rms_radius_m = float(np.sqrt(np.mean(np.sum(offsets_m ** 2, axis=1))))
        self.meter_scale = max(rms_radius_m, 1.0)

        self.prototypes_m = fit_walkable_prototypes_m(
            offsets_m,
            num_prototypes=self.num_prototypes,
            dedup_cell_m=self.split_cell_m,
            seed=self.val_seed,
        )
        self.num_prototypes = int(len(self.prototypes_m))

    def build_transform(self, train: bool):
        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std = (0.229, 0.224, 0.225)
        img_h, img_w = self._input_hw()

        if train:
            resize_h = int(round(img_h * 1.08))
            resize_w = int(round(img_w * 1.08))
            ops = [
                transforms.Resize((resize_h, resize_w)),
                transforms.RandomCrop((img_h, img_w)),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
            ]
            if self.grayscale_p > 0.0:
                ops.append(transforms.RandomGrayscale(p=self.grayscale_p))
            ops.extend([
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ])
            if self.random_erasing_p > 0.0:
                # Constant 0.0 (mean gray) avoids injecting synthetic white-noise high-freq edges
                ops.append(
                    transforms.RandomErasing(
                        p=self.random_erasing_p,
                        scale=(0.02, 0.14),
                        ratio=(0.3, 3.0),
                        value=0.0,
                    )
                )
            return transforms.Compose(ops)

        return transforms.Compose([
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])

    # ==================== Model & Optimization ====================

    def configure(self, device):
        if self.prototypes_m is not None:
            self.num_prototypes = int(len(self.prototypes_m))

        self.model = LandmarkGeoNet(
            backbone_name=self.backbone_name,
            pretrained=self.pretrained,
            hidden_dim=self.hidden_dim,
            num_landmarks=self.num_landmarks,
            use_hf_branch=self.use_hf_branch,
            use_geom_readout=self.use_geom_readout,
            head_mode=self.head_mode,
            num_prototypes=self.num_prototypes,
            max_offset_m=self.max_offset_m,
            dropout=self.dropout,
        ).to(device)
        self.model.freeze_backbone_layers(self.unfreeze_blocks)

        backbone_params = [p for p in self.model.backbone.parameters() if p.requires_grad]
        backbone_ids = {id(p) for p in self.model.backbone.parameters()}
        head_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in backbone_ids]

        param_groups = [{"params": head_params, "lr": self.lr}]
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": self.lr * self.backbone_lr_mult})

        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        total_ep = max(1, int(getattr(self, "total_epochs", 25)))
        warmup = max(0, min(self.warmup_epochs, total_ep - 1))

        def lr_lambda(epoch_idx: int) -> float:
            if warmup > 0 and epoch_idx < warmup:
                return float(epoch_idx + 1) / float(warmup + 1)
            progress = float(epoch_idx - warmup) / float(max(1, total_ep - warmup))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
            return max(0.01, cosine)

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        self.scaler = make_grad_scaler(enabled=self.use_amp and device.type == "cuda")

    def on_epoch_end(self, epoch: int, metrics: dict):
        if self.scheduler is not None:
            self.scheduler.step()

    # ==================== Losses ====================

    def _compute_diversity_loss(self, attn: torch.Tensor) -> torch.Tensor:
        m = attn.shape[1]
        if m <= 1 or self.lambda_div <= 0.0:
            return attn.new_zeros(())
        normed = F.normalize(attn, p=2, dim=-1)
        gram = torch.matmul(normed, normed.transpose(-1, -2))  # (B, M, M)
        eye = torch.eye(m, device=attn.device, dtype=attn.dtype).unsqueeze(0)
        off_diag = gram * (1.0 - eye)
        return (off_diag * off_diag).sum() / float(attn.shape[0] * m * (m - 1))

    def train_step(self, images, gps_targets, device) -> dict:
        self.model.train()
        images = images.to(device, non_blocking=True)

        origin = torch.as_tensor(self.origin_latlon, dtype=torch.float64)
        m_per_deg = torch.as_tensor(self.meters_per_deg, dtype=torch.float64)
        xy_m = ((gps_targets.to(device="cpu", dtype=torch.float64) - origin) * m_per_deg).to(
            device=device, dtype=torch.float32
        )

        self.optimizer.zero_grad(set_to_none=True)
        amp_on = self.use_amp and device.type == "cuda"
        with amp_autocast(device, enabled=amp_on):
            out = self.model(images)

        attn = out["attn"].float()
        loss_div = self._compute_diversity_loss(attn)

        if self.head_mode == "prototypes":
            protos = torch.as_tensor(self.prototypes_m, device=device, dtype=torch.float32)  # (K, 2)
            logits = out["proto_logits"].float()  # (B, K)
            offsets_m = out["proto_offsets_m"].float()  # (B, K, 2)

            sq_dists = ((xy_m.unsqueeze(1) - protos.unsqueeze(0)) ** 2).sum(dim=-1)  # (B, K)
            soft_q = F.softmax(-sq_dists / (2.0 * (self.proto_sigma_m ** 2)), dim=-1)
            log_p = F.log_softmax(logits, dim=-1)
            loss_proto = (soft_q * (torch.log(soft_q.clamp(min=1e-8)) - log_p)).sum(dim=-1).mean()

            cand_xy = protos.unsqueeze(0) + offsets_m  # (B, K, 2)
            coord_scale = 20.0
            per_proto_err = F.smooth_l1_loss(
                cand_xy / coord_scale,
                xy_m.unsqueeze(1).expand_as(cand_xy) / coord_scale,
                beta=0.25,
                reduction="none",
            ).sum(dim=-1)  # (B, K)
            loss_local = (soft_q * per_proto_err).sum(dim=-1).mean()

            probs = F.softmax(logits, dim=-1)
            soft_xy = (probs.unsqueeze(-1) * cand_xy).sum(dim=1)  # (B, 2)
            euc_dist = torch.sqrt(((soft_xy - xy_m) ** 2).sum(dim=-1) + 1e-6)
            loss_euc = F.smooth_l1_loss(euc_dist / coord_scale, torch.zeros_like(euc_dist), beta=0.25)
            loss_coord = loss_local + 0.5 * loss_euc
        else:
            loss_proto = attn.new_zeros(())
            norm_targets = xy_m / float(self.meter_scale)
            loss_coord = F.smooth_l1_loss(out["direct_norm_xy"].float(), norm_targets, beta=0.2)

        loss = loss_proto + 1.5 * loss_coord + self.lambda_div * loss_div

        if self.scaler is not None and amp_on:
            self.scaler.scale(loss).backward()
            if self.grad_clip_norm > 0.0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

        return {
            "loss": float(loss.item()),
            "proto_loss": float(loss_proto.item()),
            "coord_loss": float(loss_coord.item()),
        }

    # ==================== Spatial Consensus Inference ====================

    def _decode_prototypes_consensus(
        self,
        logits: np.ndarray,
        offsets_m: np.ndarray,
    ) -> np.ndarray:
        """Mode-anchored local spatial consensus decoding (prevents cross-campus averaging)."""
        protos = self.prototypes_m.astype(np.float64)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=1, keepdims=True)

        # Prototype-to-prototype neighborhood adjacency within local_radius_m
        proto_dists = np.linalg.norm(protos[:, None, :] - protos[None, :, :], axis=-1)  # (K, K)
        adj = (proto_dists <= self.local_radius_m).astype(np.float64)

        # Pick winning campus neighborhood by total probability mass within local_radius_m
        consensus_scores = probs @ adj.T  # (B, K)
        win_idx = np.argmax(consensus_scores, axis=1)  # (B,)

        local_mask = adj[win_idx]  # (B, K)
        local_probs = probs * local_mask
        denom = np.sum(local_probs, axis=1, keepdims=True)
        local_probs = np.where(denom > 1e-9, local_probs / np.maximum(denom, 1e-9), probs)

        cand_xy = protos[None, :, :] + offsets_m.astype(np.float64)  # (B, K, 2)
        return np.sum(local_probs[:, :, None] * cand_xy, axis=1)  # (B, 2)

    def predict_batch(self, images, device) -> np.ndarray:
        self.model.eval()
        images = images.to(device, non_blocking=True)
        amp_on = self.use_amp and device.type == "cuda"
        with torch.no_grad(), amp_autocast(device, enabled=amp_on):
            out = self.model(images)

        if self.head_mode == "prototypes":
            logits = out["proto_logits"].float().cpu().numpy().astype(np.float64)
            offsets_m = out["proto_offsets_m"].float().cpu().numpy().astype(np.float64)
            pred_xy = self._decode_prototypes_consensus(logits, offsets_m)
        else:
            norm_preds = out["direct_norm_xy"].float().cpu().numpy().astype(np.float64)
            pred_xy = norm_preds * float(self.meter_scale)

        gps_preds = self._meters_to_latlon(pred_xy)
        return gps_preds.astype(np.float32)

    # ==================== Serialization ====================

    def state_dict(self) -> dict:
        return {
            "backbone_name": self.backbone_name,
            "image_size": self.image_size,
            "portrait_4_3": self.portrait_4_3,
            "hidden_dim": self.hidden_dim,
            "num_landmarks": self.num_landmarks,
            "use_hf_branch": self.use_hf_branch,
            "use_geom_readout": self.use_geom_readout,
            "head_mode": self.head_mode,
            "num_prototypes": self.num_prototypes,
            "proto_sigma_m": self.proto_sigma_m,
            "max_offset_m": self.max_offset_m,
            "local_radius_m": self.local_radius_m,
            "dropout": self.dropout,
            "split_mode": self.split_mode,
            "split_cell_m": self.split_cell_m,
            "val_per_cell": self.val_per_cell,
            "origin_latlon": self.origin_latlon.tolist() if self.origin_latlon is not None else None,
            "meters_per_deg": self.meters_per_deg.tolist() if self.meters_per_deg is not None else None,
            "meter_scale": self.meter_scale,
            "prototypes_m": self.prototypes_m.tolist() if self.prototypes_m is not None else None,
            "model_state_dict": self.model.state_dict() if self.model is not None else None,
        }

    def load_state_dict(self, state: dict):
        self.backbone_name = state.get("backbone_name", self.backbone_name)
        self.image_size = int(state.get("image_size", self.image_size))
        self.portrait_4_3 = bool(state.get("portrait_4_3", self.portrait_4_3))
        self.hidden_dim = int(state.get("hidden_dim", self.hidden_dim))
        self.num_landmarks = int(state.get("num_landmarks", self.num_landmarks))
        self.use_hf_branch = bool(state.get("use_hf_branch", self.use_hf_branch))
        self.use_geom_readout = bool(state.get("use_geom_readout", self.use_geom_readout))
        self.head_mode = str(state.get("head_mode", self.head_mode))
        self.num_prototypes = int(state.get("num_prototypes", self.num_prototypes))
        self.proto_sigma_m = float(state.get("proto_sigma_m", self.proto_sigma_m))
        self.max_offset_m = float(state.get("max_offset_m", self.max_offset_m))
        self.local_radius_m = float(state.get("local_radius_m", self.local_radius_m))
        self.dropout = float(state.get("dropout", self.dropout))
        self.split_mode = state.get("split_mode", self.split_mode)
        self.split_cell_m = float(state.get("split_cell_m", self.split_cell_m))
        self.val_per_cell = int(state.get("val_per_cell", self.val_per_cell))

        if state.get("origin_latlon") is not None:
            self.origin_latlon = np.asarray(state["origin_latlon"], dtype=np.float64)
            self.meters_per_deg = np.asarray(state["meters_per_deg"], dtype=np.float64)
            self.meter_scale = float(state["meter_scale"])
        if state.get("prototypes_m") is not None:
            self.prototypes_m = np.asarray(state["prototypes_m"], dtype=np.float32)
            self.num_prototypes = int(len(self.prototypes_m))

        need_rebuild = (
            self.model is None
            or self.model.num_prototypes != self.num_prototypes
            or self.model.head_mode != self.head_mode
            or self.model.num_landmarks != self.num_landmarks
            or self.model.use_hf_branch != self.use_hf_branch
            or self.model.use_geom_readout != self.use_geom_readout
        )
        if need_rebuild:
            dev = next(self.model.parameters()).device if self.model is not None else torch.device("cpu")
            self.model = LandmarkGeoNet(
                backbone_name=self.backbone_name,
                pretrained=False,
                hidden_dim=self.hidden_dim,
                num_landmarks=self.num_landmarks,
                use_hf_branch=self.use_hf_branch,
                use_geom_readout=self.use_geom_readout,
                head_mode=self.head_mode,
                num_prototypes=self.num_prototypes,
                max_offset_m=self.max_offset_m,
                dropout=self.dropout,
            ).to(dev)
        if state.get("model_state_dict") is not None:
            self.model.load_state_dict(state["model_state_dict"])
