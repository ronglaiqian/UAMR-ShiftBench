"""SCP-TriCA model for inference."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Conv1d)):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MultiScaleResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(),
        )
        self.conv5x5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, 5, stride, 2, bias=False),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(),
        )
        self.post_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = torch.cat([self.conv3x3(x), self.conv5x5(x)], dim=1)
        return F.relu(self.post_conv(x) + residual)


class STFTBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, 64, 5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.branch = nn.Sequential(
            self._make_layer(64, 64, 2, stride=1),
            self._make_layer(64, 128, 2, stride=2),
            self._make_layer(128, 256, 2, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    @staticmethod
    def _make_layer(in_channels: int, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        blocks = [MultiScaleResidualBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            blocks.append(MultiScaleResidualBlock(out_channels, out_channels))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat_map = self.branch(self.initial_conv(x))
        pooled = self.pool(feat_map).flatten(1)
        return feat_map, pooled


class CrossAttention(nn.Module):
    """Cross-attention that updates only the first cls token."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        q = self.wq(x[:, 0:1])
        k = self.wk(x)
        v = self.wv(x)
        q = q.reshape(batch, 1, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        k = k.reshape(batch, tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        v = v.reshape(batch, tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(batch, 1, channels)
        return self.proj_drop(self.proj(out))


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        has_mlp: bool = False,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, num_heads, qkv_bias, attn_drop, drop)
        self.has_mlp = has_mlp
        if has_mlp:
            self.norm2 = nn.LayerNorm(dim)
            hidden = int(dim * mlp_ratio)
            self.mlp = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(hidden, dim),
                nn.Dropout(drop),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls = x[:, 0:1] + self.attn(self.norm1(x))
        if self.has_mlp:
            cls = cls + self.mlp(self.norm2(cls))
        return cls


class P2P4Encoder1D(nn.Module):
    def __init__(self, dim: int = 192, num_tokens: int = 64, tf_layers: int = 1, tf_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(num_tokens)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_tokens, dim))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=tf_heads, batch_first=True, dropout=dropout)
        self.encoder = nn.TransformerEncoder(layer, num_layers=tf_layers)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, p2p4: torch.Tensor) -> torch.Tensor:
        batch = p2p4.size(0)
        x = self.pool(self.conv(p2p4)).transpose(1, 2)
        cls = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, x], dim=1)
        return self.encoder(self.drop(x + self.pos_embed[:, : x.size(1)]))


class STFTTokenize(nn.Module):
    def __init__(self, token_hw: Tuple[int, int] = (8, 8), dim: int = 256, tf_layers: int = 1, tf_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.token_hw = token_hw
        num_tokens = token_hw[0] * token_hw[1]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_tokens, dim))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=tf_heads,
            dim_feedforward=dim * 2,
            batch_first=True,
            dropout=dropout,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=tf_layers)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        batch = feat_map.size(0)
        patches = F.adaptive_avg_pool2d(feat_map, self.token_hw).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(batch, -1, -1)
        tokens = torch.cat([cls, patches], dim=1)
        return self.encoder(self.drop(tokens + self.pos_embed[:, : tokens.size(1)]))


class AdaptiveGateFusion(nn.Module):
    def __init__(self, dim: int, gate_hidden_ratio: float = 1.0, dropout: float = 0.0):
        super().__init__()
        hidden_dim = max(dim, int(dim * gate_hidden_ratio))
        self.gate_net = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, raw_cls: torch.Tensor, updated_cls: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.gate_net(torch.cat([raw_cls, updated_cls], dim=-1)))
        return (1.0 - gate) * raw_cls + gate * updated_cls, gate


class Stage2SelectiveGateClassifier(nn.Module):
    """SCP-TriCA classifier."""

    def __init__(
        self,
        num_classes: int = 7,
        p2p4_dim: int = 192,
        p2p4_tokens: int = 64,
        stft_token_hw: Tuple[int, int] = (8, 8),
        cyc_token_hw: Tuple[int, int] = (8, 8),
        cross_heads_2d: int = 4,
        cross_heads_1d: int = 4,
        dropout: float = 0.3,
        gate_dropout: float = 0.0,
    ):
        super().__init__()
        self.stft_backbone = STFTBackbone()
        self.stft_tokenizer = STFTTokenize(stft_token_hw, 256, 1, cross_heads_2d, dropout * 0.5)
        self.cyc_backbone = STFTBackbone()
        self.cyc_tokenizer = STFTTokenize(cyc_token_hw, 256, 1, cross_heads_2d, dropout * 0.5)
        self.p2p4_encoder = P2P4Encoder1D(p2p4_dim, p2p4_tokens, 1, 4, 0.0)
        self.cross_stft_reads_cyc = CrossAttentionBlock(256, cross_heads_2d, has_mlp=False)
        self.cross_cyc_reads_stft = CrossAttentionBlock(256, cross_heads_2d, has_mlp=False)
        self.fuse_2d_cls = nn.Sequential(
            nn.Linear(256 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.proj_2d_to_p2p4 = nn.Linear(256, p2p4_dim)
        self.cross_2d_reads_p2p4 = CrossAttentionBlock(p2p4_dim, cross_heads_1d, has_mlp=False)
        self.stage2_gate = AdaptiveGateFusion(p2p4_dim, dropout=gate_dropout)
        self.revert_p2p4_to_2d = nn.Linear(p2p4_dim, 256)
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )
        self.apply(init_weights)

    def forward(self, stft: torch.Tensor, cyc: torch.Tensor, p2: torch.Tensor, p4: torch.Tensor, return_intermediate: bool = False):
        feat_stft, _ = self.stft_backbone(stft)
        tok_stft = self.stft_tokenizer(feat_stft)
        feat_cyc, _ = self.cyc_backbone(cyc)
        tok_cyc = self.cyc_tokenizer(feat_cyc)

        cls_stft = self.cross_stft_reads_cyc(torch.cat([tok_stft[:, 0:1], tok_cyc[:, 1:]], dim=1)).squeeze(1)
        cls_cyc = self.cross_cyc_reads_stft(torch.cat([tok_cyc[:, 0:1], tok_stft[:, 1:]], dim=1)).squeeze(1)
        cls_2d = self.fuse_2d_cls(torch.cat([cls_stft, cls_cyc], dim=1))

        tok_p2p4 = self.p2p4_encoder(torch.stack([p2, p4], dim=1))
        cls_raw = self.proj_2d_to_p2p4(cls_2d)
        cls_updated = self.cross_2d_reads_p2p4(torch.cat([cls_raw.unsqueeze(1), tok_p2p4[:, 1:]], dim=1)).squeeze(1)
        cls_fused, gate = self.stage2_gate(cls_raw, cls_updated)
        cls_final = self.revert_p2p4_to_2d(cls_fused)
        logits = self.classifier(cls_final)

        if return_intermediate:
            return {
                "logits": logits,
                "tok_stft": tok_stft,
                "tok_cyc": tok_cyc,
                "tok_p2p4": tok_p2p4,
                "cls_2d": cls_2d,
                "cls_2d_proj_raw": cls_raw,
                "cls_p2p4_upd": cls_updated,
                "cls_stage2_fused": cls_fused,
                "gate_p2p4": gate,
                "cls_final": cls_final,
            }
        return logits


__all__ = ["Stage2SelectiveGateClassifier"]
