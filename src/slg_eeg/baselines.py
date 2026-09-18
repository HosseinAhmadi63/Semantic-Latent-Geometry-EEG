from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BASELINE_NAMES = (
    "EEGNet",
    "ConvNet",
    "CapsNet",
    "S3T",
    "ConvNeXt",
    "MTCA-CapsNet",
    "Conformer",
    "LMDA-Net",
    "STCapsNet",
)


def _channels_time(x: Tensor, channels: int) -> Tensor:
    if x.ndim != 3:
        raise ValueError("baseline input must have shape B x T x C or B x C x T")
    if x.shape[1] == channels:
        return x
    if x.shape[2] == channels:
        return x.transpose(1, 2)
    raise ValueError("input channel count does not match the model")


def _odd_kernel(value: int, minimum: int = 3) -> int:
    resolved = max(minimum, int(value))
    return resolved if resolved % 2 == 1 else resolved - 1


class EEGClassifier(nn.Module):
    def __init__(self, input_channels: int, num_classes: int = 2) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.binary = num_classes == 2
        self.output_width = 1 if self.binary else num_classes

    def _input(self, x: Tensor) -> Tensor:
        return _channels_time(x, self.input_channels)

    def probabilities(self, x: Tensor) -> Tensor:
        logits = self.forward(x)
        if self.binary:
            return torch.sigmoid(logits).reshape(-1)
        return torch.softmax(logits, dim=1)


class EEGNet(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__(input_channels, num_classes)
        temporal_kernel = _odd_kernel(min(63, max(7, samples // 2)))
        separable_kernel = _odd_kernel(min(31, max(5, samples // 4)))
        self.temporal = nn.Sequential(
            nn.Conv2d(1, 8, (1, temporal_kernel), padding=(0, temporal_kernel // 2), bias=False),
            nn.BatchNorm2d(8),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(8, 16, (input_channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(
                16,
                16,
                (1, separable_kernel),
                padding=(0, separable_kernel // 2),
                groups=16,
                bias=False,
            ),
            nn.Conv2d(16, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(128, self.output_width)

    def forward(self, x: Tensor) -> Tensor:
        x = self._input(x).unsqueeze(1)
        x = self.separable(self.spatial(self.temporal(x)))
        return self.output(x.flatten(1))


class ConvNet(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__(input_channels, num_classes)
        temporal_kernel = _odd_kernel(min(15, max(3, samples // 8)))
        self.temporal = nn.Conv2d(
            1,
            25,
            (1, temporal_kernel),
            padding=(0, temporal_kernel // 2),
            bias=False,
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(25, 25, (input_channels, 1), bias=False),
            nn.BatchNorm2d(25),
            nn.ELU(),
            nn.MaxPool2d((1, 2)),
            nn.Dropout(dropout),
        )
        blocks: list[nn.Module] = []
        previous = 25
        for width in (50, 100, 200):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(previous, width, (1, 5), padding=(0, 2), bias=False),
                    nn.BatchNorm2d(width),
                    nn.ELU(),
                    nn.MaxPool2d((1, 2)),
                    nn.Dropout(dropout),
                )
            )
            previous = width
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.output = nn.Linear(200, self.output_width)

    def forward(self, x: Tensor) -> Tensor:
        x = self._input(x).unsqueeze(1)
        x = self.spatial(self.temporal(x))
        x = self.blocks(x)
        return self.output(self.pool(x).flatten(1))


class DynamicRoutingCapsules(nn.Module):
    def __init__(
        self,
        input_capsules: int,
        input_dim: int,
        output_capsules: int,
        output_dim: int,
        routing_iterations: int = 3,
    ) -> None:
        super().__init__()
        self.input_capsules = int(input_capsules)
        self.input_dim = int(input_dim)
        self.output_capsules = int(output_capsules)
        self.output_dim = int(output_dim)
        self.routing_iterations = int(routing_iterations)
        self.weight = nn.Parameter(
            torch.empty(1, input_capsules, output_capsules, output_dim, input_dim)
        )
        nn.init.xavier_uniform_(self.weight)

    @staticmethod
    def squash(x: Tensor) -> Tensor:
        squared_norm = x.square().sum(dim=-1, keepdim=True)
        scale = squared_norm / (1.0 + squared_norm)
        return scale * x / torch.sqrt(squared_norm + 1e-8)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.input_capsules, self.input_dim):
            raise ValueError("capsule input shape does not match the routing layer")
        votes = torch.matmul(
            self.weight,
            x[:, :, None, :, None],
        ).squeeze(-1)
        logits = x.new_zeros(x.shape[0], self.input_capsules, self.output_capsules)
        output = votes.mean(dim=1)
        for iteration in range(self.routing_iterations):
            coupling = torch.softmax(logits, dim=2).unsqueeze(-1)
            output = self.squash((coupling * votes).sum(dim=1))
            if iteration + 1 < self.routing_iterations:
                logits = logits + (votes * output[:, None]).sum(dim=-1)
        return output


class CapsuleReadout(nn.Module):
    def __init__(
        self,
        input_width: int,
        num_classes: int,
        temporal_bins: int = 8,
        primary_capsules: int = 8,
        primary_dim: int = 8,
        output_dim: int = 16,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.binary = num_classes == 2
        self.temporal_bins = int(temporal_bins)
        self.primary_capsules = int(primary_capsules)
        self.primary_dim = int(primary_dim)
        self.projection = nn.Conv1d(
            input_width,
            primary_capsules * primary_dim,
            kernel_size=1,
        )
        self.pool = nn.AdaptiveAvgPool1d(temporal_bins)
        self.routing = DynamicRoutingCapsules(
            input_capsules=primary_capsules * temporal_bins,
            input_dim=primary_dim,
            output_capsules=num_classes,
            output_dim=output_dim,
        )

    def forward(self, x: Tensor) -> Tensor:
        projected = self.pool(self.projection(x))
        batch = projected.shape[0]
        capsules = projected.reshape(
            batch,
            self.primary_capsules,
            self.primary_dim,
            self.temporal_bins,
        )
        capsules = capsules.permute(0, 1, 3, 2).reshape(
            batch,
            self.primary_capsules * self.temporal_bins,
            self.primary_dim,
        )
        class_capsules = self.routing(capsules)
        lengths = torch.sqrt(class_capsules.square().sum(dim=-1) + 1e-8)
        if self.binary:
            return (lengths[:, 1] - lengths[:, 0]).unsqueeze(1)
        return lengths


class CapsNet(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(input_channels, num_classes)
        kernel = _odd_kernel(min(15, max(5, samples // 8)))
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Conv1d(64, 64, 5, padding=2, groups=8, bias=False),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.capsules = CapsuleReadout(64, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.capsules(self.stem(self._input(x)))


class S3T(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        d_model: int = 64,
        heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(input_channels, num_classes)
        self.spatial = nn.Sequential(
            nn.Conv1d(input_channels, d_model, 1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ELU(),
        )
        self.scales = nn.ModuleList(
            [
                nn.Conv1d(
                    d_model,
                    d_model,
                    kernel,
                    padding=kernel // 2,
                    groups=d_model,
                    bias=False,
                )
                for kernel in (3, 7, 15)
            ]
        )
        self.fusion = nn.Conv1d(d_model * 3, d_model, 1)
        layer = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, self.output_width)

    def forward(self, x: Tensor) -> Tensor:
        x = self.spatial(self._input(x))
        x = self.fusion(torch.cat([branch(x) for branch in self.scales], dim=1))
        x = self.transformer(x.transpose(1, 2))
        return self.output(self.norm(x.mean(dim=1)))


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, width: int, expansion: int = 4, drop: float = 0.0) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width)
        self.linear1 = nn.Linear(width, width * expansion)
        self.linear2 = nn.Linear(width * expansion, width)
        self.scale = nn.Parameter(torch.ones(width) * 1e-6)
        self.dropout = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.depthwise(x).transpose(1, 2)
        x = self.linear2(F.gelu(self.linear1(self.norm(x))))
        x = (x * self.scale).transpose(1, 2)
        return residual + self.dropout(x)


class ConvNeXt(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(input_channels, num_classes)
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, 64, 4, stride=2, padding=1),
            nn.BatchNorm1d(64),
        )
        self.stage1 = nn.Sequential(ConvNeXtBlock1D(64), ConvNeXtBlock1D(64))
        self.downsample = nn.Sequential(nn.BatchNorm1d(64), nn.Conv1d(64, 128, 2, stride=2))
        self.stage2 = nn.Sequential(ConvNeXtBlock1D(128), ConvNeXtBlock1D(128))
        self.norm = nn.LayerNorm(128)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(128, self.output_width)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stage1(self.stem(self._input(x)))
        x = self.stage2(self.downsample(x)).mean(dim=-1)
        return self.output(self.dropout(self.norm(x)))


class ChannelAttention1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.network = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        weights = self.network(x.mean(dim=-1)).unsqueeze(-1)
        return x * weights


class MTCACapsNet(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(input_channels, num_classes)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(input_channels, 32, kernel, padding=kernel // 2, bias=False),
                    nn.BatchNorm1d(32),
                    nn.ELU(),
                )
                for kernel in (3, 7, 15)
            ]
        )
        self.attention = ChannelAttention1D(96)
        self.dropout = nn.Dropout(dropout)
        self.capsules = CapsuleReadout(96, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self._input(x)
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.capsules(self.dropout(self.attention(x)))


class Conformer(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        d_model: int = 64,
        heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(input_channels, num_classes)
        kernel = _odd_kernel(min(25, max(7, samples // 4)))
        self.patch = nn.Sequential(
            nn.Conv2d(1, 40, (1, kernel), padding=(0, kernel // 2), bias=False),
            nn.Conv2d(40, d_model, (input_channels, 1), bias=False),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        layer = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, self.output_width)

    def forward(self, x: Tensor) -> Tensor:
        x = self._input(x).unsqueeze(1)
        x = self.patch(x).squeeze(2).transpose(1, 2)
        x = self.transformer(x)
        return self.output(self.norm(x.mean(dim=1)))


class LMDANet(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__(input_channels, num_classes)
        kernel = _odd_kernel(min(15, max(5, samples // 8)))
        self.channel_weight = nn.Parameter(torch.ones(1, input_channels, 1))
        self.temporal = nn.Sequential(
            nn.Conv2d(1, 24, (1, kernel), padding=(0, kernel // 2), bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(24, 48, (input_channels, 1), groups=24, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.attention = ChannelAttention1D(48, reduction=6)
        self.refine = nn.Sequential(
            nn.Conv1d(48, 48, 7, padding=3, groups=48, bias=False),
            nn.Conv1d(48, 96, 1, bias=False),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(96, self.output_width)

    def forward(self, x: Tensor) -> Tensor:
        x = self._input(x) * self.channel_weight
        x = self.spatial(self.temporal(x.unsqueeze(1))).squeeze(2)
        x = self.refine(self.attention(x)).mean(dim=-1)
        return self.output(x)


class STCapsNet(EEGClassifier):
    def __init__(
        self,
        input_channels: int,
        samples: int = 128,
        num_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(input_channels, num_classes)
        self.spatial = nn.Sequential(
            nn.Conv1d(input_channels, 48, 1, bias=False),
            nn.BatchNorm1d(48),
            nn.ELU(),
        )
        self.temporal = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(48, 32, kernel, padding=kernel // 2, bias=False),
                    nn.BatchNorm1d(32),
                    nn.ELU(),
                )
                for kernel in (3, 9, 17)
            ]
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(96, 96, 1, bias=False),
            nn.BatchNorm1d(96),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.capsules = CapsuleReadout(96, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.spatial(self._input(x))
        x = self.fusion(torch.cat([branch(x) for branch in self.temporal], dim=1))
        return self.capsules(x)


def _canonical_name(name: str) -> str:
    normalized = "".join(character for character in name.lower() if character.isalnum())
    names = {
        "eegnet": "EEGNet",
        "convnet": "ConvNet",
        "capsnet": "CapsNet",
        "s3t": "S3T",
        "convnext": "ConvNeXt",
        "mtcacapsnet": "MTCA-CapsNet",
        "conformer": "Conformer",
        "lmdanet": "LMDA-Net",
        "stcapsnet": "STCapsNet",
    }
    if normalized not in names:
        raise KeyError(f"unknown baseline: {name}")
    return names[normalized]


def build_baseline(
    name: str,
    input_channels: int,
    samples: int = 128,
    num_classes: int = 2,
    config: Mapping[str, Any] | None = None,
) -> EEGClassifier:
    values = dict(config or {})
    nested = values.get("baselines")
    if isinstance(nested, Mapping):
        values.update(nested)
    dropout = float(values.get("dropout", 0.5))
    canonical = _canonical_name(name)
    constructors: dict[str, type[EEGClassifier]] = {
        "EEGNet": EEGNet,
        "ConvNet": ConvNet,
        "CapsNet": CapsNet,
        "S3T": S3T,
        "ConvNeXt": ConvNeXt,
        "MTCA-CapsNet": MTCACapsNet,
        "Conformer": Conformer,
        "LMDA-Net": LMDANet,
        "STCapsNet": STCapsNet,
    }
    return constructors[canonical](
        input_channels=input_channels,
        samples=samples,
        num_classes=num_classes,
        dropout=dropout,
    )


def build_all_baselines(
    input_channels: int,
    samples: int = 128,
    num_classes: int = 2,
    config: Mapping[str, Any] | None = None,
) -> dict[str, EEGClassifier]:
    names: Sequence[str] = BASELINE_NAMES
    if config is not None:
        values = config.get("baselines", config)
        if isinstance(values, Mapping):
            names = tuple(values.get("models", names))
    return {
        _canonical_name(name): build_baseline(
            name,
            input_channels=input_channels,
            samples=samples,
            num_classes=num_classes,
            config=config,
        )
        for name in names
    }
