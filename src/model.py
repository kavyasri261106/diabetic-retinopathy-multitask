"""Multi-Task Deep Learning Architecture for DR Detection, Grading, and Lesion Localization.

Shared Encoder:
- EfficientNet-B3 (default) or EfficientNet-B0 / ResNet-50 via timm features_only
- Optional Vision Transformer (ViT) backbone for comparative research experiments

Task Branches:
1. Binary DR Detection Head (No DR vs DR Detected)
2. 5-Stage Severity Grading Head (Grades 0..4)
3. U-Net Attention Decoder with Skip Connections (4 Lesion Segmentation Masks)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import BACKBONE_NAME, NUM_CLASSES, NUM_LESION_CLASSES


class ConvBnSiLU(nn.Module):
    """Standard 3x3 Convolution -> BatchNorm -> SiLU block."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SCSEBlock(nn.Module):
    """Concurrent Spatial and Channel Squeeze-and-Excitation (scSE) attention block.

    Boosts sensitivity to tiny retinal lesions like microaneurysms inside U-Net decoder stages.
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        reduced = max(4, channels // reduction)
        self.c_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.s_se = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.c_se(x) + x * self.s_se(x)


class UNetDecoderStage(nn.Module):
    """Upsample + optional skip connection concatenation + double conv + scSE."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.conv1 = ConvBnSiLU(in_ch + skip_ch, out_ch, dropout=dropout)
        self.conv2 = ConvBnSiLU(out_ch, out_ch, dropout=0.0)
        self.att = SCSEBlock(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.conv1(x)
        x = self.conv2(x)
        return self.att(x)


class UNetLesionDecoder(nn.Module):
    """5-level U-Net decoder mapping encoder pyramid features to 4 lesion masks."""

    def __init__(
        self,
        encoder_channels: list[int],
        num_lesions: int = NUM_LESION_CLASSES,
        decoder_channels: tuple[int, int, int, int, int] = (256, 128, 64, 32, 16),
    ) -> None:
        super().__init__()
        # Expect 5 feature maps from stride 2 -> stride 32
        c0, c1, c2, c3, c4 = encoder_channels[-5:]
        d0, d1, d2, d3, d4 = decoder_channels

        self.stage1 = UNetDecoderStage(c4, c3, d0, dropout=0.10)
        self.stage2 = UNetDecoderStage(d0, c2, d1, dropout=0.05)
        self.stage3 = UNetDecoderStage(d1, c1, d2, dropout=0.05)
        self.stage4 = UNetDecoderStage(d2, c0, d3, dropout=0.0)
        self.stage5 = UNetDecoderStage(d3, 0, d4, dropout=0.0)
        self.seg_head = nn.Conv2d(d4, num_lesions, kernel_size=1)

    def forward(self, features: list[torch.Tensor], target_hw: tuple[int, int]) -> torch.Tensor:
        f0, f1, f2, f3, f4 = features[-5:]
        x = self.stage1(f4, f3)
        x = self.stage2(x, f2)
        x = self.stage3(x, f1)
        x = self.stage4(x, f0)
        x = self.stage5(x, None)
        if x.shape[2:] != target_hw:
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return self.seg_head(x)


class AvgMaxPoolingHead(nn.Module):
    """Concatenated Global Average + Global Max pooling classification head."""

    def __init__(self, in_channels: int, hidden_dim: int, out_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_channels * 2),
            nn.Dropout(dropout),
            nn.Linear(in_channels * 2, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        avg_p = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(feat, 1).flatten(1)
        return self.mlp(torch.cat([avg_p, max_p], dim=1))


class _TorchvisionEfficientNetEncoder(nn.Module):
    """Fallback multi-scale feature extractor if timm is unavailable."""

    def __init__(self, variant: str = "efficientnet_b3", pretrained: bool = True) -> None:
        super().__init__()
        import torchvision.models as tv_models

        if variant == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = tv_models.efficientnet_b0(weights=weights)
            # Feature block indices yielding strides 2, 4, 8, 16, 32
            self._tap_indices = (1, 2, 3, 5, 8)
        else:
            weights = tv_models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
            base = tv_models.efficientnet_b3(weights=weights)
            self._tap_indices = (1, 2, 3, 5, 8)

        self.blocks = base.features
        # Infer channel dims dynamically on dummy pass
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            feats = self.forward(dummy)
            self.out_channels = [int(f.shape[1]) for f in feats]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        taps: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in self._tap_indices:
                taps.append(x)
        return taps


class MultiTaskDRModel(nn.Module):
    """Explainable Multi-Task DR Detection, Severity Grading, and Lesion Localization Model."""

    def __init__(
        self,
        backbone_name: str = BACKBONE_NAME,
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        num_lesions: int = NUM_LESION_CLASSES,
        use_segmentation: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.num_lesions = num_lesions
        self.use_segmentation = use_segmentation
        self.is_vit = backbone_name.lower().startswith("vit")

        if self.is_vit:
            import timm

            self.encoder = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
            )
            embed_dim = int(self.encoder.num_features)
            self.dr_det_head = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Dropout(0.3),
                nn.Linear(embed_dim, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            self.severity_head = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Dropout(0.35),
                nn.Linear(embed_dim, 256),
                nn.GELU(),
                nn.Linear(256, num_classes),
            )
            self.unet_decoder = None
            self.use_segmentation = False
        else:
            self.encoder, enc_channels = self._build_cnn_encoder(backbone_name, pretrained)
            top_ch = enc_channels[-1]
            self.dr_det_head = AvgMaxPoolingHead(top_ch, hidden_dim=128, out_dim=1, dropout=0.30)
            self.severity_head = AvgMaxPoolingHead(
                top_ch, hidden_dim=256, out_dim=num_classes, dropout=0.35
            )
            self.unet_decoder = (
                UNetLesionDecoder(enc_channels, num_lesions=num_lesions)
                if use_segmentation
                else None
            )

    @staticmethod
    def _build_cnn_encoder(backbone_name: str, pretrained: bool) -> tuple[nn.Module, list[int]]:
        try:
            import timm

            encoder = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                features_only=True,
            )
            channels = list(encoder.feature_info.channels())
            return encoder, channels
        except Exception:
            if backbone_name in ("efficientnet_b0", "efficientnet_b3"):
                encoder = _TorchvisionEfficientNetEncoder(backbone_name, pretrained=pretrained)
                return encoder, encoder.out_channels
            raise

    def freeze_encoder(self) -> None:
        """Freeze shared encoder parameters for Stage-1 head/decoder warmup."""
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze shared encoder parameters for Stage-2 full fine-tuning."""
        for p in self.encoder.parameters():
            p.requires_grad = True

    def get_cam_target_layer(self) -> nn.Module | None:
        """Return the last convolutional block of the shared encoder for Grad-CAM."""
        if self.is_vit:
            return None
        if hasattr(self.encoder, "blocks"):
            return self.encoder.blocks[-1]
        # timm features_only encoders expose named children ending at the final stage
        children = list(self.encoder.children())
        return children[-1] if children else self.encoder

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        target_hw = (x.shape[2], x.shape[3])

        if self.is_vit:
            emb = self.encoder(x)
            return {
                "det_logits": self.dr_det_head(emb).squeeze(1),
                "grade_logits": self.severity_head(emb),
                "seg_logits": torch.zeros(
                    x.shape[0], self.num_lesions, *target_hw, device=x.device, dtype=x.dtype
                ),
            }

        features = self.encoder(x)
        top_feat = features[-1]
        det_logits = self.dr_det_head(top_feat).squeeze(1)
        grade_logits = self.severity_head(top_feat)

        if self.unet_decoder is not None:
            seg_logits = self.unet_decoder(features, target_hw=target_hw)
        else:
            seg_logits = torch.zeros(
                x.shape[0], self.num_lesions, *target_hw, device=x.device, dtype=x.dtype
            )

        return {
            "det_logits": det_logits,
            "grade_logits": grade_logits,
            "seg_logits": seg_logits,
        }


class ONNXExportWrapper(nn.Module):
    """Tuple-output wrapper around MultiTaskDRModel for clean ONNX tracing."""

    def __init__(self, model: MultiTaskDRModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(x)
        return out["det_logits"], out["grade_logits"], out["seg_logits"]


def build_model(
    backbone_name: str = BACKBONE_NAME,
    pretrained: bool = True,
    use_segmentation: bool = True,
) -> MultiTaskDRModel:
    """Factory function to construct MultiTaskDRModel from config defaults."""
    return MultiTaskDRModel(
        backbone_name=backbone_name,
        pretrained=pretrained,
        num_classes=NUM_CLASSES,
        num_lesions=NUM_LESION_CLASSES,
        use_segmentation=use_segmentation,
    )
