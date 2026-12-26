"""Experiment 06: LandmarkGeo v4 — Peak-Pair Consensus + Symmetric Cell Sampler + Multi-Layer DINOv2.

Stays as close as possible to Experiment 05 (`LandmarkGeo_v3_experiment5`) on the exact same
`proportionate_val_split` (`train = 886`, `val = 199`) while implementing Recommendations D.1–D.3
from Experiment 05 research notes:

1. [D.1] Peak-Pair Bounded-Degree Consensus Decoding (`consensus_mode="peak_pair"`):
   Replaces unnormalized neighbor summation `probs @ adj.T` (which gave packed 5-6 cell Western
   corners an unfair multiplier over isolated 1-cell Eastern walkway spots under low certainty)
   with `S_k = p_k + max_{j != k, d <= R} (exp(-d^2 / (2 * 7.5^2)) * p_j)`, followed by
   distance-weighted local interpolation within `local_radius_m`.
2. [D.2] Symmetric Cell-Balanced Training Sampler (`max_upsample_per_cell=3.5`):
   Moderately up-weights sparse 1-3 image Eastern walkway spots (`min(3.5, 8.0 / count)`) alongside
   capping dense Western burst spots (`8.0 / count`), equalizing East vs. West class priors.
3. [D.3] Multi-Layer DINOv2 Feature Fusion (`use_multilayer=True`):
   Fuses LayerNorm-aligned intermediate ViT patch tokens (`blocks[-4]`, preserving fine local
   signage/entrance details before global ViT mixing) with final semantic patch tokens at zero
   extra backbone pass cost.

Strictly uses ONLY the RGB input tensor and `(latitude, longitude)` `(x, y)` coordinates.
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
from geolocator.strategies.landmark_geo_strategy_experiment3 import (
    GeMPool2d,
    HighFreqSalienceModule,
)
from geolocator.strategies.landmark_geo_v2_nohf_experiment4 import (
    CosinePrototypeClassifier,
)
from geolocator.strategies.landmark_geo_v3_experiment5 import (
    MultiLandmarkSpatialAttentionV3,
    fit_fine_walkable_prototypes_m,
)
from geolocator.strategies.utils import (
    EARTH_RADIUS_M,
    amp_autocast,
    build_balanced_spatial_train_sampler,
    make_grad_scaler,
    proportionate_val_split,
    random_split_df,
    spatial_group_split,
)


class LandmarkGeoNetV4(nn.Module):
    """Multi-Landmark Geometric Triangulation Network v4 with Intermediate+Final DINOv2 Fusion."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_reg4_dinov2",
        pretrained: bool = True,
        use_multilayer: bool = True,
        hidden_dim: int = 256,
        num_landmarks: int = 6,
        attn_temp: float = 0.14,
        use_pos_in_keys: bool = False,
        use_distinctiveness: bool = True,
        use_sink_token: bool = True,
        use_hf_branch: bool = False,
        use_geom_readout: bool = True,
        head_mode: str = "prototypes",
        num_prototypes: int = 75,
        max_offset_m: float = 15.0,
        use_cosine_temp: bool = True,
        cls_temp: float = 0.10,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_multilayer = bool(use_multilayer)
        self.hidden_dim = int(hidden_dim)
        self.num_landmarks = int(num_landmarks)
        self.attn_temp = float(attn_temp)
        self.use_pos_in_keys = bool(use_pos_in_keys)
        self.use_distinctiveness = bool(use_distinctiveness)
        self.use_sink_token = bool(use_sink_token)
        self.use_hf_branch = bool(use_hf_branch)
        self.use_geom_readout = bool(use_geom_readout)
        self.head_mode = str(head_mode)
        self.num_prototypes = int(num_prototypes)
        self.max_offset_m = float(max_offset_m)
        self.use_cosine_temp = bool(use_cosine_temp)
        self.cls_temp = float(cls_temp)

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
        self.backbone_channels = in_ch
        self.patch_size = self._detect_patch_size()

        self._hooked_mid: torch.Tensor | None = None
        self._multilayer_active = False
        if self.use_multilayer and hasattr(self.backbone, "blocks") and len(self.backbone.blocks) >= 4:
            self._multilayer_active = True
            # Capture intermediate spatial block (Block 8 of 0..11) for sharp local sign/edge cues
            self.backbone.blocks[-4].register_forward_hook(self._capture_mid_block)

        proj_in_ch = (in_ch * 2) if self._multilayer_active else in_ch
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(proj_in_ch, self.hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, self.hidden_dim),
            nn.GELU(),
        )
        self.hf_module = HighFreqSalienceModule(self.hidden_dim) if self.use_hf_branch else None
        self.gem_pool = GeMPool2d(p=3.0)
        self.gem_norm = nn.LayerNorm(self.hidden_dim)

        self.landmark_attn = MultiLandmarkSpatialAttentionV3(
            hidden_dim=self.hidden_dim,
            num_landmarks=self.num_landmarks,
            attn_temp=self.attn_temp,
            use_pos_in_keys=self.use_pos_in_keys,
            use_distinctiveness=self.use_distinctiveness,
            use_sink_token=self.use_sink_token,
            use_hf_prior=self.use_hf_branch,
            use_geom_readout=self.use_geom_readout,
        )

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

        if self.head_mode == "prototypes":
            if self.use_cosine_temp:
                self.proto_cls_head = CosinePrototypeClassifier(
                    in_dim=joint_dim,
                    num_prototypes=self.num_prototypes,
                    dropout=dropout,
                    cls_temp=self.cls_temp,
                )
            else:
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

    def _capture_mid_block(self, _module, _inputs, output):
        self._hooked_mid = output

    def _detect_patch_size(self) -> tuple[int, int]:
        pe = getattr(self.backbone, "patch_embed", None)
        if pe is not None and hasattr(pe, "patch_size"):
            ps = pe.patch_size
            return (int(ps[0]), int(ps[1])) if isinstance(ps, (tuple, list)) else (int(ps), int(ps))
        return (16, 16)

    def _feat_to_grid(self, feat: torch.Tensor, img_h: int, img_w: int, normalize_tokens: bool = False) -> torch.Tensor:
        if feat.ndim == 4:
            if feat.shape[1] == self.backbone_channels:
                return feat
            if feat.shape[-1] == self.backbone_channels:
                return feat.permute(0, 3, 1, 2).contiguous()
        if feat.ndim == 3:
            n_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
            patch_tokens = feat[:, n_prefix:, :]
            if normalize_tokens:
                patch_tokens = F.layer_norm(
                    patch_tokens.float(),
                    (patch_tokens.shape[-1],),
                ).to(feat.dtype)
            hp = img_h // self.patch_size[0]
            wp = img_w // self.patch_size[1]
            if hp * wp != patch_tokens.shape[1]:
                side = int(round(math.sqrt(patch_tokens.shape[1])))
                hp, wp = side, patch_tokens.shape[1] // max(side, 1)
            return patch_tokens.transpose(1, 2).reshape(feat.shape[0], -1, hp, wp).contiguous()
        raise RuntimeError(f"Unexpected backbone feature shape: {tuple(feat.shape)}")

    def _extract_spatial_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._hooked_mid = None
        feat_final = self.backbone.forward_features(x)
        mid_raw = self._hooked_mid
        self._hooked_mid = None

        img_h, img_w = x.shape[-2], x.shape[-1]
        final_grid = self._feat_to_grid(feat_final, img_h, img_w, normalize_tokens=False)
        if self._multilayer_active and mid_raw is not None:
            mid_grid = self._feat_to_grid(mid_raw, img_h, img_w, normalize_tokens=True)
            fused_in = torch.cat([final_grid, mid_grid], dim=1)
        else:
            fused_in = final_grid
        return fused_in, final_grid

    @staticmethod
    def _compute_patch_distinctiveness(raw_map: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            b, _, hp, wp = raw_map.shape
            toks = F.normalize(raw_map.detach().float().flatten(2).transpose(1, 2), p=2, dim=-1)
            sim = torch.matmul(toks, toks.transpose(-1, -2))
            redundancy = F.relu(sim).mean(dim=-1)
            raw_dist = -redundancy
            mean_d = raw_dist.mean(dim=-1, keepdim=True)
            std_d = raw_dist.std(dim=-1, keepdim=True, unbiased=False) + 1e-5
            norm_dist = ((raw_dist - mean_d) / std_d).clamp(-3.0, 3.0)
            return norm_dist.view(b, 1, hp, wp)

    def freeze_backbone_layers(self, unfreeze_blocks: int = 4):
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
        fused_raw, final_grid = self._extract_spatial_maps(x)
        spatial = self.spatial_proj(fused_raw)
        hp, wp = spatial.shape[-2], spatial.shape[-1]
        n_spatial = hp * wp

        if self.hf_module is not None:
            hf_feat, hf_bias, hf_energy = self.hf_module(x, (hp, wp))
            spatial = spatial + hf_feat
        else:
            hf_bias, hf_energy = None, None

        device_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            dist_bias = self._compute_patch_distinctiveness(final_grid) if self.use_distinctiveness else None
            gem_tok = self.gem_norm(self.gem_pool(spatial)).unsqueeze(1)
            slots, attn_all, attn_norm, active_mass, geom = self.landmark_attn(
                spatial,
                dist_bias=dist_bias,
                hf_bias=hf_bias,
            )
            seq = torch.cat([gem_tok, slots], dim=1)
            tri = self.triangulator(seq)

            global_out = tri[:, 0, :]
            land_tokens = tri[:, 1:, :]
            gate_logits = self.slot_gate(land_tokens).squeeze(-1) + torch.log(active_mass.clamp(min=1e-4))
            slot_weights = F.softmax(gate_logits, dim=-1)
            land_out = (land_tokens * slot_weights.unsqueeze(-1)).sum(dim=1)
            joint = self.joint_norm(torch.cat([global_out, land_out], dim=-1))

            out = {
                "attn_all": attn_all,
                "n_spatial": n_spatial,
            }
            if self.head_mode == "prototypes":
                out["proto_logits"] = self.proto_cls_head(joint)
                raw_off = self.proto_offset_head(joint).view(-1, self.num_prototypes, 2)
                out["proto_offsets_m"] = self.max_offset_m * torch.tanh(raw_off)
            else:
                out["direct_norm_xy"] = self.direct_head(joint)

            if return_attention:
                out["attn_grid"] = attn_norm.view(-1, self.num_landmarks, hp, wp)
                out["geom"] = geom
                out["slot_weights"] = slot_weights
                out["active_mass"] = active_mass
                if hf_energy is not None:
                    out["hf_map"] = hf_energy

        return out


# ==================== Strategy Registration (Experiment 06) ====================

@register_strategy("LandmarkGeo_v4_experiment6")
class LandmarkGeoV4Experiment6Strategy(Strategy):
    """Experiment 06: Peak-Pair Decoding + Symmetric Cell Sampler + Multi-Layer DINOv2."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_reg4_dinov2",
        pretrained: bool = True,
        use_multilayer: bool = True,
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
        max_upsample_per_cell: float = 3.5,
        use_amp: bool = True,
        **kwargs,
    ):
        self.backbone_name = str(backbone_name)
        self.pretrained = bool(pretrained)
        self.use_multilayer = bool(use_multilayer)
        self.image_size = int(image_size)
        self.portrait_4_3 = bool(portrait_4_3)
        self.unfreeze_blocks = int(unfreeze_blocks)
        self.hidden_dim = int(hidden_dim)
        self.num_landmarks = int(num_landmarks)
        self.attn_temp = float(attn_temp)
        self.use_pos_in_keys = bool(use_pos_in_keys)
        self.use_distinctiveness = bool(use_distinctiveness)
        self.use_sink_token = bool(use_sink_token)
        self.use_hf_branch = bool(use_hf_branch)
        self.use_geom_readout = bool(use_geom_readout)
        self.use_zoom_crop = bool(use_zoom_crop)
        self.micro_rotate_deg = float(micro_rotate_deg)
        self.micro_translate = float(micro_translate)
        self.head_mode = str(head_mode)
        self.num_prototypes = int(num_prototypes)
        self.proto_sigma_m = float(proto_sigma_m)
        self.offset_sigma_m = float(offset_sigma_m)
        self.max_offset_m = float(max_offset_m)
        self.local_radius_m = float(local_radius_m)
        self.consensus_mode = str(consensus_mode)
        self.consensus_pair_sigma_m = float(consensus_pair_sigma_m)
        self.use_cosine_temp = bool(use_cosine_temp)
        self.cls_temp = float(cls_temp)
        self.decode_temp = float(decode_temp)
        self.use_far_penalty = bool(use_far_penalty)
        self.lambda_far = float(lambda_far)
        self.far_margin_m = float(far_margin_m)
        self.use_sat_loss = bool(use_sat_loss)
        self.sat_scale_m = float(sat_scale_m)
        self.sat_eps_m = float(sat_eps_m)
        self.sat_leaky_alpha = float(sat_leaky_alpha)
        self.use_global_soft_xy = bool(use_global_soft_xy)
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
        self.max_upsample_per_cell = float(max_upsample_per_cell)
        self.use_amp = bool(use_amp)
        self.total_epochs = 25
        self.kwargs = kwargs

        self.origin_latlon: np.ndarray | None = None
        self.meters_per_deg: np.ndarray | None = None
        self.meter_scale: float | None = None
        self.prototypes_m: np.ndarray | None = None

        self.model: LandmarkGeoNetV4 | None = None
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

    # ==================== Splits, Balanced Sampler & (x, y) Metadata ====================

    def split_train_val(self, train_df):
        if self.split_mode == "random":
            return random_split_df(train_df, val_ratio=self.val_ratio, seed=self.val_seed)

        xy_only = train_df.drop(columns=["GPSImgDirection"], errors="ignore")
        if self.split_mode == "spatial":
            return spatial_group_split(
                xy_only,
                val_ratio=self.val_ratio,
                seed=self.val_seed,
                cell_size_m=self.split_cell_m,
                val_per_cell=self.val_per_cell,
            )
        return proportionate_val_split(
            xy_only,
            val_ratio=self.val_ratio,
            seed=self.val_seed,
            cell_size_m=self.split_cell_m,
            max_val_per_cell=self.val_per_cell,
        )

    def build_train_sampler(self, train_df):
        if not self.balance_train_spots or len(train_df) < 2:
            return None
        return build_balanced_spatial_train_sampler(
            train_df,
            cell_size_m=self.split_cell_m,
            target_per_cell=self.max_train_per_cell,
            max_upsample=self.max_upsample_per_cell,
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

        self.prototypes_m = fit_fine_walkable_prototypes_m(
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
            ops = []
            if self.use_zoom_crop:
                resize_h = int(round(img_h * 1.08))
                resize_w = int(round(img_w * 1.08))
                ops.extend([
                    transforms.Resize((resize_h, resize_w)),
                    transforms.RandomCrop((img_h, img_w)),
                ])
            else:
                ops.append(transforms.Resize((img_h, img_w)))
                if self.micro_rotate_deg > 0.0 or self.micro_translate > 0.0:
                    translate = (self.micro_translate, self.micro_translate) if self.micro_translate > 0.0 else None
                    ops.append(
                        transforms.RandomAffine(
                            degrees=self.micro_rotate_deg,
                            translate=translate,
                            fill=(124, 116, 104),
                        )
                    )

            ops.append(transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05))
            if self.grayscale_p > 0.0:
                ops.append(transforms.RandomGrayscale(p=self.grayscale_p))
            ops.extend([
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ])
            if self.random_erasing_p > 0.0:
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

        self.model = LandmarkGeoNetV4(
            backbone_name=self.backbone_name,
            pretrained=self.pretrained,
            use_multilayer=self.use_multilayer,
            hidden_dim=self.hidden_dim,
            num_landmarks=self.num_landmarks,
            attn_temp=self.attn_temp,
            use_pos_in_keys=self.use_pos_in_keys,
            use_distinctiveness=self.use_distinctiveness,
            use_sink_token=self.use_sink_token,
            use_hf_branch=self.use_hf_branch,
            use_geom_readout=self.use_geom_readout,
            head_mode=self.head_mode,
            num_prototypes=self.num_prototypes,
            max_offset_m=self.max_offset_m,
            use_cosine_temp=self.use_cosine_temp,
            cls_temp=self.cls_temp,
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

    def _compute_diversity_loss(self, attn_all: torch.Tensor, n_spatial: int) -> torch.Tensor:
        m = attn_all.shape[1]
        if m <= 1 or self.lambda_div <= 0.0:
            return attn_all.new_zeros(())
        normed_all = F.normalize(attn_all, p=2, dim=-1)
        normed_spatial = normed_all[:, :, :n_spatial]
        gram = torch.matmul(normed_spatial, normed_spatial.transpose(-1, -2))
        eye = torch.eye(m, device=attn_all.device, dtype=attn_all.dtype).unsqueeze(0)
        off_diag = gram * (1.0 - eye)
        return (off_diag * off_diag).sum() / float(attn_all.shape[0] * m * (m - 1))

    def _saturated_meter_distance(self, diff_xy_m: torch.Tensor) -> torch.Tensor:
        sq_dist = (diff_xy_m * diff_xy_m).sum(dim=-1)
        eps = max(self.sat_eps_m, 1e-3)
        smooth_d = torch.sqrt(sq_dist + eps * eps) - eps
        if not self.use_sat_loss:
            return smooth_d
        s = max(self.sat_scale_m, 1.0)
        return s * torch.tanh(smooth_d / s) + self.sat_leaky_alpha * smooth_d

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

        attn_all = out["attn_all"].float()
        n_spatial = int(out["n_spatial"])
        loss_div = self._compute_diversity_loss(attn_all, n_spatial=n_spatial)

        if self.head_mode == "prototypes":
            protos = torch.as_tensor(self.prototypes_m, device=device, dtype=torch.float32)
            logits = out["proto_logits"].float()
            offsets_m = out["proto_offsets_m"].float()

            proto_diff = xy_m.unsqueeze(1) - protos.unsqueeze(0)
            sq_dists = (proto_diff * proto_diff).sum(dim=-1)
            proto_dists = torch.sqrt(sq_dists + 1e-6)

            soft_q = F.softmax(-sq_dists / (2.0 * (self.proto_sigma_m ** 2)), dim=-1)
            log_p = F.log_softmax(logits, dim=-1)
            loss_kl = (soft_q * (torch.log(soft_q.clamp(min=1e-8)) - log_p)).sum(dim=-1).mean()

            probs = F.softmax(logits, dim=-1)
            if self.use_far_penalty and self.lambda_far > 0.0:
                far_weight = torch.tanh(F.relu(proto_dists - self.far_margin_m) / 35.0)
                loss_far = (probs * far_weight).sum(dim=-1).mean()
            else:
                loss_far = attn_all.new_zeros(())
            loss_proto = loss_kl + self.lambda_far * loss_far

            cand_xy = protos.unsqueeze(0) + offsets_m
            coord_scale = 20.0
            per_proto_sat_m = self._saturated_meter_distance(cand_xy - xy_m.unsqueeze(1)) / coord_scale
            offset_q = F.softmax(-sq_dists / (2.0 * (self.offset_sigma_m ** 2)), dim=-1)
            loss_coord = (offset_q * per_proto_sat_m).sum(dim=-1).mean()

            if self.use_global_soft_xy:
                soft_xy = (probs.unsqueeze(-1) * cand_xy).sum(dim=1)
                loss_euc = self._saturated_meter_distance(soft_xy - xy_m).mean() / coord_scale
                loss_coord = loss_coord + 0.5 * loss_euc
        else:
            loss_proto = attn_all.new_zeros(())
            pred_xy_m = out["direct_norm_xy"].float() * float(self.meter_scale)
            loss_coord = self._saturated_meter_distance(pred_xy_m - xy_m).mean() / 20.0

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

    # ==================== Bounded-Degree Peak-Pair Consensus Inference ====================

    def _decode_prototypes_consensus(
        self,
        logits: np.ndarray,
        offsets_m: np.ndarray,
    ) -> np.ndarray:
        """Select winning prototype without dense-cluster degree bias, then interpolate locally."""
        protos = self.prototypes_m.astype(np.float64)
        k_num = len(protos)
        temp = max(float(self.decode_temp), 1e-3)
        scaled = (logits - np.max(logits, axis=1, keepdims=True)) / temp
        probs = np.exp(scaled)
        probs /= np.sum(probs, axis=1, keepdims=True)

        proto_dists = np.linalg.norm(protos[:, None, :] - protos[None, :, :], axis=-1)  # (K, K)
        in_radius = (proto_dists <= self.local_radius_m).astype(np.float64)
        sigma = max(float(self.consensus_pair_sigma_m), 1.0)
        gauss_kernel = np.exp(-(proto_dists ** 2) / (2.0 * (sigma ** 2))) * in_radius

        if self.consensus_mode == "peak_pair" and k_num > 1:
            # S_k = p_k + max_{j != k, d <= R} (gauss_w(k, j) * p_j):
            # - Bounded to at most ONE best neighbor regardless of whether a zone has 1 or 8 packed cells!
            # - Eliminates the 5x Western density magnet under flat uncertainty while preserving
            #   true boundary pairs where probability splits across two adjacent cells.
            off_diag_kernel = gauss_kernel * (1.0 - np.eye(k_num, dtype=np.float64))
            weighted_neighbors = probs[:, None, :] * off_diag_kernel[None, :, :]  # (B, K, K)
            best_neighbor_support = np.max(weighted_neighbors, axis=-1)  # (B, K)
            consensus_scores = probs + best_neighbor_support
        else:
            # Fallback degree-normalized sum
            deg = np.maximum(np.sum(in_radius, axis=1, keepdims=True).T, 1.0)
            consensus_scores = (probs @ in_radius.T) / np.sqrt(deg)

        win_idx = np.argmax(consensus_scores, axis=1)  # (B,)

        local_weights = gauss_kernel[win_idx]  # (B, K)
        local_probs = probs * local_weights
        denom = np.sum(local_probs, axis=1, keepdims=True)
        local_probs = np.where(denom > 1e-9, local_probs / np.maximum(denom, 1e-9), probs)

        cand_xy = protos[None, :, :] + offsets_m.astype(np.float64)
        return np.sum(local_probs[:, :, None] * cand_xy, axis=1)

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
            "use_multilayer": self.use_multilayer,
            "image_size": self.image_size,
            "portrait_4_3": self.portrait_4_3,
            "hidden_dim": self.hidden_dim,
            "num_landmarks": self.num_landmarks,
            "attn_temp": self.attn_temp,
            "use_pos_in_keys": self.use_pos_in_keys,
            "use_distinctiveness": self.use_distinctiveness,
            "use_sink_token": self.use_sink_token,
            "use_hf_branch": self.use_hf_branch,
            "use_geom_readout": self.use_geom_readout,
            "head_mode": self.head_mode,
            "num_prototypes": self.num_prototypes,
            "proto_sigma_m": self.proto_sigma_m,
            "offset_sigma_m": self.offset_sigma_m,
            "max_offset_m": self.max_offset_m,
            "local_radius_m": self.local_radius_m,
            "consensus_mode": self.consensus_mode,
            "consensus_pair_sigma_m": self.consensus_pair_sigma_m,
            "use_cosine_temp": self.use_cosine_temp,
            "cls_temp": self.cls_temp,
            "decode_temp": self.decode_temp,
            "dropout": self.dropout,
            "split_mode": self.split_mode,
            "split_cell_m": self.split_cell_m,
            "val_per_cell": self.val_per_cell,
            "val_ratio": self.val_ratio,
            "val_seed": self.val_seed,
            "origin_latlon": self.origin_latlon.tolist() if self.origin_latlon is not None else None,
            "meters_per_deg": self.meters_per_deg.tolist() if self.meters_per_deg is not None else None,
            "meter_scale": self.meter_scale,
            "prototypes_m": self.prototypes_m.tolist() if self.prototypes_m is not None else None,
            "model_state_dict": self.model.state_dict() if self.model is not None else None,
        }

    def load_state_dict(self, state: dict):
        self.backbone_name = state.get("backbone_name", self.backbone_name)
        self.use_multilayer = bool(state.get("use_multilayer", self.use_multilayer))
        self.image_size = int(state.get("image_size", self.image_size))
        self.portrait_4_3 = bool(state.get("portrait_4_3", self.portrait_4_3))
        self.hidden_dim = int(state.get("hidden_dim", self.hidden_dim))
        self.num_landmarks = int(state.get("num_landmarks", self.num_landmarks))
        self.attn_temp = float(state.get("attn_temp", self.attn_temp))
        self.use_pos_in_keys = bool(state.get("use_pos_in_keys", self.use_pos_in_keys))
        self.use_distinctiveness = bool(state.get("use_distinctiveness", self.use_distinctiveness))
        self.use_sink_token = bool(state.get("use_sink_token", self.use_sink_token))
        self.use_hf_branch = bool(state.get("use_hf_branch", self.use_hf_branch))
        self.use_geom_readout = bool(state.get("use_geom_readout", self.use_geom_readout))
        self.head_mode = str(state.get("head_mode", self.head_mode))
        self.num_prototypes = int(state.get("num_prototypes", self.num_prototypes))
        self.proto_sigma_m = float(state.get("proto_sigma_m", self.proto_sigma_m))
        self.offset_sigma_m = float(state.get("offset_sigma_m", self.offset_sigma_m))
        self.max_offset_m = float(state.get("max_offset_m", self.max_offset_m))
        self.local_radius_m = float(state.get("local_radius_m", self.local_radius_m))
        self.consensus_mode = str(state.get("consensus_mode", self.consensus_mode))
        self.consensus_pair_sigma_m = float(state.get("consensus_pair_sigma_m", self.consensus_pair_sigma_m))
        self.use_cosine_temp = bool(state.get("use_cosine_temp", self.use_cosine_temp))
        self.cls_temp = float(state.get("cls_temp", self.cls_temp))
        self.decode_temp = float(state.get("decode_temp", self.decode_temp))
        self.dropout = float(state.get("dropout", self.dropout))
        self.split_mode = state.get("split_mode", self.split_mode)
        self.split_cell_m = float(state.get("split_cell_m", self.split_cell_m))
        self.val_per_cell = int(state.get("val_per_cell", self.val_per_cell))
        self.val_ratio = float(state.get("val_ratio", self.val_ratio))
        self.val_seed = int(state.get("val_seed", self.val_seed))

        if state.get("origin_latlon") is not None:
            self.origin_latlon = np.asarray(state["origin_latlon"], dtype=np.float64)
            self.meters_per_deg = np.asarray(state["meters_per_deg"], dtype=np.float64)
            self.meter_scale = float(state["meter_scale"])
        if state.get("prototypes_m") is not None:
            self.prototypes_m = np.asarray(state["prototypes_m"], dtype=np.float32)
            self.num_prototypes = int(len(self.prototypes_m))

        need_rebuild = (
            self.model is None
            or self.model.use_multilayer != self.use_multilayer
            or self.model.num_prototypes != self.num_prototypes
            or self.model.head_mode != self.head_mode
            or self.model.num_landmarks != self.num_landmarks
            or self.model.use_pos_in_keys != self.use_pos_in_keys
            or self.model.use_distinctiveness != self.use_distinctiveness
            or self.model.use_sink_token != self.use_sink_token
            or self.model.use_hf_branch != self.use_hf_branch
            or self.model.use_geom_readout != self.use_geom_readout
            or self.model.use_cosine_temp != self.use_cosine_temp
        )
        if need_rebuild:
            dev = next(self.model.parameters()).device if self.model is not None else torch.device("cpu")
            self.model = LandmarkGeoNetV4(
                backbone_name=self.backbone_name,
                pretrained=False,
                use_multilayer=self.use_multilayer,
                hidden_dim=self.hidden_dim,
                num_landmarks=self.num_landmarks,
                attn_temp=self.attn_temp,
                use_pos_in_keys=self.use_pos_in_keys,
                use_distinctiveness=self.use_distinctiveness,
                use_sink_token=self.use_sink_token,
                use_hf_branch=self.use_hf_branch,
                use_geom_readout=self.use_geom_readout,
                head_mode=self.head_mode,
                num_prototypes=self.num_prototypes,
                max_offset_m=self.max_offset_m,
                use_cosine_temp=self.use_cosine_temp,
                cls_temp=self.cls_temp,
                dropout=self.dropout,
            ).to(dev)
        if state.get("model_state_dict") is not None:
            self.model.load_state_dict(state["model_state_dict"])
