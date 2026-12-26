"""Experiment 07: LandmarkGeo v5 — Clean Isolation of Peak-Pair Consensus on Experiment 05 Base.

Implements Recommendations D.1–D.3 from Experiment 06 (`geo_dinov2_v4_research_notes.txt`):
Forms a strict 1-variable controlled upgrade over Experiment 05 (`LandmarkGeo_v3_experiment5`) on the
exact same `proportionate_val_split` (`train = 886`, `val = 199`):

1. [D.1] Pure Final-Layer Semantic DINOv2 Tokens (`use_multilayer=False`):
   Reverts Experiment 06's intermediate `Block 8` fusion (`768 -> 256`), which re-introduced low/mid-level
   floor, curb, and manhole texture distraction into the spatial attention slots. Restores Experiment 05's
   clean semantic `Block 11` projection (`384 -> 256`).
2. [D.2] Burst-Capped Sampler Without Single-Photo Upsampling (`max_upsample_per_cell=1.0`):
   Reverts Experiment 06's `3.5x` sparse-cell repetition back to `min(1.0, 8.0 / cell_count)` (identical
   to Experiment 05's `build_spatial_train_sampler`), preserving full epoch gradient budget for multi-angle
   campus junctions.
3. [D.3] Isolated Peak-Pair Bounded-Degree Consensus Decoding (`consensus_mode="peak_pair"`):
   Retains ONLY the inference-time `peak_pair` neighborhood consensus (`S_k = p_k + max_{j != k, d <= R}
   w_{kj} * p_j` with `sigma = 7.5 m`, `R = 11.0 m`) that eliminated the `197.7 m` East-to-West outlier
   in Experiment 06 without giving dense 5–6 cell Western hubs an unfair probability-sum multiplier.

Also supports `consensus_mode="degree_norm"` and `consensus_mode="raw_sum"` (Exp 05 behavior) for clean
decoder ablations. Strictly uses ONLY the RGB input tensor and `(latitude, longitude)` `(x, y)` targets.
"""
from __future__ import annotations

import numpy as np

from geolocator.strategies import register_strategy
from geolocator.strategies.landmark_geo_v4_experiment6 import LandmarkGeoV4Experiment6Strategy


@register_strategy("LandmarkGeo_v5_experiment7")
class LandmarkGeoV5Experiment7Strategy(LandmarkGeoV4Experiment6Strategy):
    """Experiment 07: Experiment 05 Semantic Architecture & Sampler + Isolated Peak-Pair Consensus."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_reg4_dinov2",
        pretrained: bool = True,
        use_multilayer: bool = False,
        image_size: int = 336,
        portrait_4_3: bool = True,
        unfreeze_blocks: int = 4,
        hidden_dim: int = 256,
        num_landmarks: int = 6,
        attn_temp: float = 0.14,
        use_pos_in_keys: bool = False,
        use_distinctiveness: bool = True,
        use_sink_token: bool = True,
        use_hf_branch: bool = False,
        use_geom_readout: bool = True,
        use_zoom_crop: bool = False,
        micro_rotate_deg: float = 1.5,
        micro_translate: float = 0.02,
        head_mode: str = "prototypes",
        num_prototypes: int = 80,
        proto_sigma_m: float = 4.5,
        offset_sigma_m: float = 8.0,
        max_offset_m: float = 15.0,
        local_radius_m: float = 11.0,
        consensus_mode: str = "peak_pair",
        consensus_pair_sigma_m: float = 7.5,
        use_cosine_temp: bool = True,
        cls_temp: float = 0.10,
        decode_temp: float = 0.65,
        use_far_penalty: bool = True,
        lambda_far: float = 0.60,
        far_margin_m: float = 12.0,
        use_sat_loss: bool = True,
        sat_scale_m: float = 50.0,
        sat_eps_m: float = 1.5,
        sat_leaky_alpha: float = 0.05,
        use_global_soft_xy: bool = False,
        dropout: float = 0.25,
        lambda_div: float = 0.05,
        random_erasing_p: float = 0.35,
        grayscale_p: float = 0.15,
        lr: float = 2.5e-4,
        backbone_lr_mult: float = 0.12,
        weight_decay: float = 5e-4,
        warmup_epochs: int = 2,
        grad_clip_norm: float = 1.0,
        val_ratio: float = 0.18,
        val_seed: int = 42,
        split_mode: str = "proportionate",
        split_cell_m: float = 5.0,
        val_per_cell: int = 12,
        balance_train_spots: bool = True,
        max_train_per_cell: float = 8.0,
        max_upsample_per_cell: float = 1.0,
        use_amp: bool = True,
        **kwargs,
    ):
        super().__init__(
            backbone_name=backbone_name,
            pretrained=pretrained,
            use_multilayer=use_multilayer,
            image_size=image_size,
            portrait_4_3=portrait_4_3,
            unfreeze_blocks=unfreeze_blocks,
            hidden_dim=hidden_dim,
            num_landmarks=num_landmarks,
            attn_temp=attn_temp,
            use_pos_in_keys=use_pos_in_keys,
            use_distinctiveness=use_distinctiveness,
            use_sink_token=use_sink_token,
            use_hf_branch=use_hf_branch,
            use_geom_readout=use_geom_readout,
            use_zoom_crop=use_zoom_crop,
            micro_rotate_deg=micro_rotate_deg,
            micro_translate=micro_translate,
            head_mode=head_mode,
            num_prototypes=num_prototypes,
            proto_sigma_m=proto_sigma_m,
            offset_sigma_m=offset_sigma_m,
            max_offset_m=max_offset_m,
            local_radius_m=local_radius_m,
            consensus_mode=consensus_mode,
            consensus_pair_sigma_m=consensus_pair_sigma_m,
            use_cosine_temp=use_cosine_temp,
            cls_temp=cls_temp,
            decode_temp=decode_temp,
            use_far_penalty=use_far_penalty,
            lambda_far=lambda_far,
            far_margin_m=far_margin_m,
            use_sat_loss=use_sat_loss,
            sat_scale_m=sat_scale_m,
            sat_eps_m=sat_eps_m,
            sat_leaky_alpha=sat_leaky_alpha,
            use_global_soft_xy=use_global_soft_xy,
            dropout=dropout,
            lambda_div=lambda_div,
            random_erasing_p=random_erasing_p,
            grayscale_p=grayscale_p,
            lr=lr,
            backbone_lr_mult=backbone_lr_mult,
            weight_decay=weight_decay,
            warmup_epochs=warmup_epochs,
            grad_clip_norm=grad_clip_norm,
            val_ratio=val_ratio,
            val_seed=val_seed,
            split_mode=split_mode,
            split_cell_m=split_cell_m,
            val_per_cell=val_per_cell,
            balance_train_spots=balance_train_spots,
            max_train_per_cell=max_train_per_cell,
            max_upsample_per_cell=max_upsample_per_cell,
            use_amp=use_amp,
            **kwargs,
        )

    def _decode_prototypes_consensus(
        self,
        logits: np.ndarray,
        offsets_m: np.ndarray,
    ) -> np.ndarray:
        """Decode prototype logits + local offsets with selectable consensus mode (`peak_pair`, `degree_norm`, `raw_sum`)."""
        protos = self.prototypes_m.astype(np.float64)
        k_num = len(protos)
        temp = max(float(self.decode_temp), 1e-3)
        scaled = (logits - np.max(logits, axis=1, keepdims=True)) / temp
        probs = np.exp(scaled)
        probs /= np.sum(probs, axis=1, keepdims=True)

        proto_dists = np.linalg.norm(protos[:, None, :] - protos[None, :, :], axis=-1)  # (K, K)
        in_radius = (proto_dists <= self.local_radius_m).astype(np.float64)

        if self.consensus_mode == "raw_sum":
            # Exact Experiment 05 decoding (for controlled comparison)
            consensus_scores = probs @ in_radius.T
            win_idx = np.argmax(consensus_scores, axis=1)
            local_weights = in_radius[win_idx]
        else:
            sigma = max(float(self.consensus_pair_sigma_m), 1.0)
            gauss_kernel = np.exp(-(proto_dists ** 2) / (2.0 * (sigma ** 2))) * in_radius
            if self.consensus_mode == "peak_pair" and k_num > 1:
                off_diag_kernel = gauss_kernel * (1.0 - np.eye(k_num, dtype=np.float64))
                weighted_neighbors = probs[:, None, :] * off_diag_kernel[None, :, :]  # (B, K, K)
                best_neighbor_support = np.max(weighted_neighbors, axis=-1)  # (B, K)
                consensus_scores = probs + best_neighbor_support
            else:
                deg = np.maximum(np.sum(in_radius, axis=1, keepdims=True).T, 1.0)
                consensus_scores = (probs @ in_radius.T) / np.sqrt(deg)
            win_idx = np.argmax(consensus_scores, axis=1)
            local_weights = gauss_kernel[win_idx]

        local_probs = probs * local_weights
        denom = np.sum(local_probs, axis=1, keepdims=True)
        local_probs = np.where(denom > 1e-9, local_probs / np.maximum(denom, 1e-9), probs)

        cand_xy = protos[None, :, :] + offsets_m.astype(np.float64)
        return np.sum(local_probs[:, :, None] * cand_xy, axis=1)
