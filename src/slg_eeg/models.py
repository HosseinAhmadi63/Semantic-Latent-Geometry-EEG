from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    values = dict(config)
    nested = config.get(name)
    if isinstance(nested, Mapping):
        values.update(nested)
    return values


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 128, max_len: int = 128) -> None:
        super().__init__()
        if d_model < 1 or max_len < 1:
            raise ValueError("d_model and max_len must be positive")
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(position * scale)
        odd_width = encoding[:, 1::2].shape[1]
        encoding[:, 1::2] = torch.cos(position * scale[:odd_width])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=True)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError("positional encoding expects B x T x D")
        if x.shape[1] > self.encoding.shape[1] or x.shape[2] != self.encoding.shape[2]:
            raise ValueError("input shape is incompatible with positional encoding")
        return x + self.encoding[:, : x.shape[1]].to(device=x.device, dtype=x.dtype)


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        heads: int = 8,
        ffn_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % heads != 0:
            raise ValueError("d_model must be divisible by heads")
        self.attention = nn.MultiheadAttention(
            d_model,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        attended, _ = self.attention(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attended))
        feedforward = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.norm2(x + self.dropout(feedforward))


class DualCNNTransformerAutoencoder(nn.Module):
    def __init__(
        self,
        input_channels: int = 124,
        window_size: int = 128,
        conv_filters: Sequence[int] = (64, 128),
        kernel_size: int = 3,
        d_model: int = 128,
        heads: int = 8,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        ffn_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        filters = tuple(int(value) for value in conv_filters)
        if input_channels < 1 or window_size < 1:
            raise ValueError("input_channels and window_size must be positive")
        if len(filters) != 2 or min(filters) < 1:
            raise ValueError("conv_filters must contain two positive values")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if encoder_layers < 1 or decoder_layers < 1:
            raise ValueError("encoder_layers and decoder_layers must be positive")
        self.input_channels = int(input_channels)
        self.window_size = int(window_size)
        self.conv_filters = filters
        self.kernel_size = int(kernel_size)
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.encoder_layer_count = int(encoder_layers)
        self.decoder_layer_count = int(decoder_layers)
        self.ffn_dim = int(ffn_dim)
        self.dropout_probability = float(dropout)
        padding = kernel_size // 2
        self.cnn_encoder = nn.Sequential(
            nn.Conv1d(input_channels, filters[0], kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(filters[0], filters[1], kernel_size, padding=padding),
            nn.ReLU(),
        )
        self.encoder_norm = nn.LayerNorm(filters[1])
        self.encoder_projection = nn.Linear(filters[1], d_model)
        self.positional_encoding = SinusoidalPositionalEncoding(d_model, window_size)
        self.transformer_encoder = nn.ModuleList(
            [
                SelfAttentionBlock(d_model, heads, ffn_dim, dropout)
                for _ in range(encoder_layers)
            ]
        )
        self.transformer_decoder = nn.ModuleList(
            [
                SelfAttentionBlock(d_model, heads, ffn_dim, dropout)
                for _ in range(decoder_layers)
            ]
        )
        self.decoder_projection = nn.Linear(d_model, filters[1])
        self.cnn_decoder = nn.Sequential(
            nn.ConvTranspose1d(
                filters[1],
                filters[1],
                kernel_size,
                padding=padding,
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                filters[1],
                filters[0],
                kernel_size,
                padding=padding,
            ),
            nn.ReLU(),
        )
        self.decoder_norm = nn.LayerNorm(filters[0])
        self.output_layer = nn.Conv1d(
            filters[0],
            input_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def _validate(self, x: Tensor) -> None:
        if x.ndim != 3:
            raise ValueError("autoencoder expects B x T x C")
        if x.shape[2] != self.input_channels:
            raise ValueError("input channel count does not match the model")
        if x.shape[1] > self.window_size:
            raise ValueError("input sequence exceeds window_size")

    def encode(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        self._validate(x)
        encoded = self.cnn_encoder(x.transpose(1, 2)).transpose(1, 2)
        encoded = self.encoder_projection(self.encoder_norm(encoded))
        encoded = self.positional_encoding(encoded)
        for block in self.transformer_encoder:
            encoded = block(encoded, key_padding_mask)
        return encoded

    def decode(self, latent: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        if latent.ndim != 3 or latent.shape[2] != self.d_model:
            raise ValueError("latent input must have shape B x T x d_model")
        decoded = latent
        for block in self.transformer_decoder:
            decoded = block(decoded, key_padding_mask)
        decoded = self.decoder_projection(decoded).transpose(1, 2)
        decoded = self.cnn_decoder(decoded).transpose(1, 2)
        decoded = self.decoder_norm(decoded).transpose(1, 2)
        return self.output_layer(decoded).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Tensor | None = None,
        return_latent: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        latent = self.encode(x, key_padding_mask)
        reconstructed = self.decode(latent, key_padding_mask)
        if return_latent:
            return reconstructed, latent
        return reconstructed

    def semantic_vectors(
        self,
        x: Tensor,
        key_padding_mask: Tensor | None = None,
        normalize: bool = True,
    ) -> Tensor:
        latent = self.encode(x, key_padding_mask)
        if key_padding_mask is None:
            vectors = latent.mean(dim=1)
        else:
            valid = (~key_padding_mask).to(latent.dtype).unsqueeze(-1)
            vectors = (latent * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return F.normalize(vectors, dim=1) if normalize else vectors

    def configuration(self) -> dict[str, Any]:
        return {
            "input_channels": self.input_channels,
            "window_size": self.window_size,
            "conv_filters": list(self.conv_filters),
            "kernel_size": self.kernel_size,
            "d_model": self.d_model,
            "heads": self.heads,
            "encoder_layers": self.encoder_layer_count,
            "decoder_layers": self.decoder_layer_count,
            "ffn_dim": self.ffn_dim,
            "dropout": self.dropout_probability,
        }


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        self.convolution = nn.Conv2d(
            2,
            1,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        weights = torch.sigmoid(self.convolution(torch.cat((average, maximum), dim=1)))
        return x * weights


class LatentPhaseClassifier(nn.Module):
    def __init__(
        self,
        filters: Sequence[int] = (64, 128, 256, 512),
        kernel_size: int = 3,
        attention_kernel_size: int = 7,
        dropout: float = 0.5,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        widths = tuple(int(value) for value in filters)
        if len(widths) != 4 or min(widths) < 1:
            raise ValueError("filters must contain four positive values")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.filters = widths
        self.num_classes = int(num_classes)
        self.binary = num_classes == 2
        blocks: list[nn.Module] = []
        input_width = 1
        for index, output_width in enumerate(widths):
            layers: list[nn.Module] = [
                nn.Conv2d(
                    input_width,
                    output_width,
                    kernel_size,
                    padding=kernel_size // 2,
                    bias=False,
                ),
                nn.BatchNorm2d(output_width),
                nn.ReLU(),
            ]
            if index < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*layers))
            input_width = output_width
        self.blocks = nn.ModuleList(blocks)
        self.spatial_attention = SpatialAttention(attention_kernel_size)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(widths[-1], 1 if self.binary else num_classes)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("phase classifier expects B x T x D or B x 1 x T x D")
        for block in self.blocks:
            x = block(x)
        x = self.spatial_attention(x)
        return self.output(self.dropout(self.pool(x).flatten(1)))

    def probabilities(self, x: Tensor) -> Tensor:
        logits = self.forward(x)
        if self.binary:
            return torch.sigmoid(logits).reshape(-1)
        return torch.softmax(logits, dim=1)

    def configuration(self) -> dict[str, Any]:
        return {
            "filters": list(self.filters),
            "num_classes": self.num_classes,
            "dropout": self.dropout.p,
            "attention_kernel_size": self.spatial_attention.convolution.kernel_size[0],
        }


def build_autoencoder(
    config: Mapping[str, Any],
    input_channels: int | None = None,
) -> DualCNNTransformerAutoencoder:
    values = _section(config, "encoder")
    preprocessing = config.get("preprocessing", {})
    sampling_rate = 128
    window_seconds = 1.0
    if isinstance(preprocessing, Mapping):
        sampling_rate = int(preprocessing.get("sampling_rate_hz", sampling_rate))
        window_seconds = float(preprocessing.get("window_seconds", window_seconds))
    channels = input_channels
    if channels is None:
        dataset = config.get("dataset", {})
        channels = int(dataset.get("expected_eeg_channels", 124)) if isinstance(dataset, Mapping) else 124
    return DualCNNTransformerAutoencoder(
        input_channels=int(channels),
        window_size=int(values.get("window_size", round(sampling_rate * window_seconds))),
        conv_filters=tuple(values.get("conv_filters", (64, 128))),
        kernel_size=int(values.get("kernel_size", 3)),
        d_model=int(values.get("d_model", 128)),
        heads=int(values.get("heads", 8)),
        encoder_layers=int(values.get("encoder_layers", 2)),
        decoder_layers=int(values.get("decoder_layers", 2)),
        ffn_dim=int(values.get("ffn_dim", 256)),
        dropout=float(values.get("dropout", 0.1)),
    )


def build_phase_classifier(
    config: Mapping[str, Any],
    num_classes: int = 2,
) -> LatentPhaseClassifier:
    values = _section(config, "decoder")
    return LatentPhaseClassifier(
        filters=tuple(values.get("filters", (64, 128, 256, 512))),
        kernel_size=int(values.get("kernel_size", 3)),
        attention_kernel_size=int(values.get("attention_kernel_size", 7)),
        dropout=float(values.get("dropout", 0.5)),
        num_classes=num_classes,
    )


HierarchicalEEGAutoencoder = DualCNNTransformerAutoencoder
SemanticFeatureClassifier = LatentPhaseClassifier
