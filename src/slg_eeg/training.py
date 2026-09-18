from __future__ import annotations

import copy
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset

from .metrics import (
    binary_classification_metrics,
    class_weights,
    multiclass_classification_metrics,
    youden_threshold,
)
from .models import DualCNNTransformerAutoencoder


class ArrayDataset(Dataset[Any]):
    def __init__(self, inputs: Any, targets: Any | None = None) -> None:
        if not hasattr(inputs, "__len__") or not hasattr(inputs, "__getitem__"):
            raise TypeError("inputs must support indexing")
        if targets is not None and len(inputs) != len(targets):
            raise ValueError("inputs and targets must have the same length")
        self.inputs = inputs
        self.targets = targets

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> Any:
        inputs = self.inputs[index]
        if isinstance(inputs, Tensor):
            input_tensor = inputs.to(dtype=torch.float32)
        else:
            array = np.asarray(inputs)
            input_tensor = torch.as_tensor(array.copy() if not array.flags.writeable else array).float()
        if self.targets is None:
            return input_tensor
        targets = self.targets[index]
        target_tensor = targets if isinstance(targets, Tensor) else torch.as_tensor(targets)
        return input_tensor, target_tensor


def set_deterministic(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.allow_tf32 = not deterministic
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = not deterministic
    if deterministic and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    requested = "auto" if device is None else str(device).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    resolved = torch.device(requested)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if resolved.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable")
    return resolved


def _section(config: Mapping[str, Any] | None, section: str) -> dict[str, Any]:
    values = dict(config or {})
    nested = values.get(section)
    if isinstance(nested, Mapping):
        values.update(nested)
    if "early_stopping_min_delta" in values:
        values.setdefault("min_delta", values["early_stopping_min_delta"])
    if "scheduler_factor" in values:
        values.setdefault("lr_factor", values["scheduler_factor"])
    if "scheduler_patience" in values:
        values.setdefault("lr_patience", values["scheduler_patience"])
    if "scheduler_min_lr" in values:
        values.setdefault("min_lr", values["scheduler_min_lr"])
    return values


def as_dataset(inputs: Any, targets: Any | None = None) -> Dataset[Any]:
    if isinstance(inputs, Dataset):
        if targets is not None:
            raise ValueError("targets must already be embedded in a Dataset")
        return inputs
    if targets is None and not isinstance(inputs, np.ndarray | Tensor | list | tuple):
        if hasattr(inputs, "__len__") and hasattr(inputs, "__getitem__"):
            return inputs
    return ArrayDataset(inputs, targets)


def make_data_loader(
    data: Any,
    targets: Any | None = None,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        as_dataset(data, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )


def grouped_split_indices(
    sample_count: int,
    validation_fraction: float = 0.1,
    seed: int = 42,
    groups: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if sample_count < 2 or not 0.0 < validation_fraction < 1.0:
        raise ValueError("split requires at least two samples and a fraction between zero and one")
    generator = np.random.default_rng(seed)
    if groups is None:
        permutation = generator.permutation(sample_count)
        validation_count = min(
            sample_count - 1,
            max(1, int(round(sample_count * validation_fraction))),
        )
        return permutation[validation_count:], permutation[:validation_count]
    group_array = np.asarray(groups).reshape(-1)
    if group_array.size != sample_count:
        raise ValueError("groups must align with samples")
    unique = np.unique(group_array)
    if unique.size < 2:
        raise ValueError("grouped validation requires at least two groups")
    shuffled = generator.permutation(unique)
    validation_group_count = min(
        unique.size - 1,
        max(1, int(round(unique.size * validation_fraction))),
    )
    validation_groups = shuffled[:validation_group_count]
    validation = np.flatnonzero(np.isin(group_array, validation_groups))
    training = np.flatnonzero(~np.isin(group_array, validation_groups))
    return training, validation


def split_dataset(
    data: Any,
    targets: Any | None = None,
    validation_fraction: float = 0.1,
    seed: int = 42,
    groups: Any | None = None,
) -> tuple[Subset[Any], Subset[Any]]:
    dataset = as_dataset(data, targets)
    training, validation = grouped_split_indices(
        len(dataset),
        validation_fraction=validation_fraction,
        seed=seed,
        groups=groups,
    )
    return Subset(dataset, training.tolist()), Subset(dataset, validation.tolist())


def _unpack(batch: Any) -> tuple[Any, Any | None, Any | None]:
    if isinstance(batch, Mapping):
        inputs = next(
            (batch[key] for key in ("inputs", "input", "x", "eeg", "latent") if key in batch),
            None,
        )
        targets = next(
            (batch[key] for key in ("targets", "target", "y", "label", "labels") if key in batch),
            None,
        )
        mask = next(
            (batch[key] for key in ("key_padding_mask", "padding_mask", "mask") if key in batch),
            None,
        )
        if inputs is None:
            raise KeyError("batch mapping has no input field")
        return inputs, targets, mask
    if isinstance(batch, tuple | list):
        if len(batch) == 0:
            raise ValueError("batch cannot be empty")
        return batch[0], batch[1] if len(batch) > 1 else None, None
    return batch, None, None


def _targets(dataset: Dataset[Any]) -> np.ndarray:
    if isinstance(dataset, ArrayDataset) and dataset.targets is not None:
        return np.asarray(dataset.targets).reshape(-1)
    if isinstance(dataset, Subset):
        return _targets(dataset.dataset)[np.asarray(dataset.indices, dtype=np.int64)]
    tensors = getattr(dataset, "tensors", None)
    if isinstance(tensors, tuple) and len(tensors) > 1:
        values = tensors[1]
        return (values.detach().cpu().numpy() if isinstance(values, Tensor) else np.asarray(values)).reshape(-1)
    output: list[np.ndarray] = []
    for index in range(len(dataset)):
        _, target, _ = _unpack(dataset[index])
        if target is None:
            raise ValueError("dataset does not contain targets")
        value = target.detach().cpu().numpy() if isinstance(target, Tensor) else np.asarray(target)
        output.append(value.reshape(-1))
    return np.concatenate(output) if output else np.empty(0)


def _cpu_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: ReduceLROnPlateau | None = None,
    epoch: int | None = None,
    history: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": _cpu_state(model),
        "epoch": epoch,
        "history": dict(history or {}),
        "metadata": dict(metadata or {}),
    }
    configuration = getattr(model, "configuration", None)
    if callable(configuration):
        payload["model_configuration"] = configuration()
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, destination)
    return destination


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: ReduceLROnPlateau | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping) or "model_state_dict" not in payload:
        raise ValueError("checkpoint is invalid")
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return dict(payload)


def _components(
    model: nn.Module,
    values: Mapping[str, Any],
) -> tuple[Adam, ReduceLROnPlateau]:
    optimizer = Adam(
        model.parameters(),
        lr=float(values.get("learning_rate", values.get("lr", 1e-3))),
        weight_decay=float(values.get("weight_decay", 0.0)),
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(values.get("lr_factor", 0.5)),
        patience=int(values.get("lr_patience", 5)),
        min_lr=float(values.get("min_lr", 1e-7)),
    )
    return optimizer, scheduler


def _loader_options(values: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "batch_size": int(values.get("batch_size", 64)),
        "num_workers": int(values.get("num_workers", 0)),
        "pin_memory": bool(values.get("pin_memory", device.type == "cuda")),
    }


def _autoencoder_epoch(
    model: DualCNNTransformerAutoencoder,
    loader: DataLoader[Any],
    device: torch.device,
    optimizer: Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    count = 0
    for batch in loader:
        inputs, _, mask = _unpack(batch)
        input_tensor = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        mask_tensor = None if mask is None else torch.as_tensor(mask, dtype=torch.bool, device=device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            reconstruction = model(input_tensor, key_padding_mask=mask_tensor)
            if not isinstance(reconstruction, Tensor):
                raise TypeError("autoencoder returned an invalid value")
            loss = nn.functional.mse_loss(reconstruction, input_tensor)
            if training:
                loss.backward()
                optimizer.step()
        total += float(loss.detach()) * input_tensor.shape[0]
        count += input_tensor.shape[0]
    if count == 0:
        raise ValueError("data loader is empty")
    return total / count


def train_autoencoder(
    model: DualCNNTransformerAutoencoder,
    train_data: Any,
    validation_data: Any | None = None,
    config: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    validation_groups: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    values = _section(config, "encoder")
    seed = int(values.get("seed", 42))
    set_deterministic(seed, bool(values.get("deterministic", True)))
    resolved_device = resolve_device(device if device is not None else values.get("device"))
    if validation_data is None:
        training_dataset, validation_dataset = split_dataset(
            train_data,
            validation_fraction=float(values.get("validation_fraction", 0.1)),
            seed=seed,
            groups=validation_groups,
        )
    else:
        training_dataset = as_dataset(train_data)
        validation_dataset = as_dataset(validation_data)
    options = _loader_options(values, resolved_device)
    training_loader = make_data_loader(
        training_dataset,
        batch_size=options["batch_size"],
        shuffle=True,
        seed=seed,
        num_workers=options["num_workers"],
        pin_memory=options["pin_memory"],
    )
    validation_loader = make_data_loader(
        validation_dataset,
        batch_size=options["batch_size"],
        seed=seed,
        num_workers=options["num_workers"],
        pin_memory=options["pin_memory"],
    )
    model.to(resolved_device)
    optimizer, scheduler = _components(model, values)
    max_epochs = int(values.get("max_epochs", values.get("epochs", 350)))
    patience = int(values.get("early_stopping_patience", 50))
    min_delta = float(values.get("min_delta", 1e-7))
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and early stopping patience must be positive")
    history: dict[str, Any] = {
        "train_loss": [],
        "validation_loss": [],
        "learning_rate": [],
        "seed": seed,
        "device": str(resolved_device),
        "training_samples": len(training_dataset),
        "validation_samples": len(validation_dataset),
    }
    best_state = _cpu_state(model)
    best_optimizer = copy.deepcopy(optimizer.state_dict())
    best_scheduler = copy.deepcopy(scheduler.state_dict())
    best_loss = float("inf")
    best_epoch = -1
    stale = 0
    for epoch in range(max_epochs):
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        train_loss = _autoencoder_epoch(model, training_loader, resolved_device, optimizer)
        with torch.no_grad():
            validation_loss = _autoencoder_epoch(
                model,
                validation_loader,
                resolved_device,
                None,
            )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        improved = validation_loss < best_loss - min_delta
        if improved:
            best_loss = validation_loss
            best_epoch = epoch
            stale = 0
            best_state = _cpu_state(model)
        else:
            stale += 1
        scheduler.step(validation_loss)
        if improved:
            best_optimizer = copy.deepcopy(optimizer.state_dict())
            best_scheduler = copy.deepcopy(scheduler.state_dict())
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    optimizer.load_state_dict(best_optimizer)
    scheduler.load_state_dict(best_scheduler)
    model.to(resolved_device)
    history.update(
        {
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "epochs_ran": len(history["train_loss"]),
            "stopped_early": len(history["train_loss"]) < max_epochs,
        }
    )
    if checkpoint_path is not None:
        saved = save_checkpoint(
            checkpoint_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=best_epoch,
            history=history,
            metadata=metadata,
        )
        history["checkpoint"] = str(saved)
    return history


def _classifier_criterion(
    model: nn.Module,
    training_targets: np.ndarray,
    values: Mapping[str, Any],
    device: torch.device,
) -> nn.Module:
    binary = bool(getattr(model, "binary", True))
    balanced = str(values.get("class_weight", "balanced")).lower() == "balanced"
    if binary:
        if balanced:
            counts = np.bincount(training_targets.astype(np.int64), minlength=2)
            positive_weight = counts[0] / max(counts[1], 1)
            weight_tensor = torch.tensor([positive_weight], dtype=torch.float32, device=device)
            return nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
        return nn.BCEWithLogitsLoss()
    if balanced:
        width = int(getattr(model, "num_classes", training_targets.max() + 1))
        weights = torch.as_tensor(
            class_weights(training_targets, width),
            dtype=torch.float32,
            device=device,
        )
        return nn.CrossEntropyLoss(weight=weights)
    return nn.CrossEntropyLoss()


def _classifier_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    criterion: nn.Module,
    optimizer: Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    binary = bool(getattr(model, "binary", True))
    total = 0.0
    count = 0
    for batch in loader:
        inputs, targets, _ = _unpack(batch)
        if targets is None:
            raise ValueError("classifier batch has no targets")
        input_tensor = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        if binary:
            target_tensor = torch.as_tensor(targets, dtype=torch.float32, device=device).reshape(-1, 1)
        else:
            target_tensor = torch.as_tensor(targets, dtype=torch.long, device=device).reshape(-1)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(input_tensor)
            loss = criterion(logits, target_tensor)
            if training:
                loss.backward()
                optimizer.step()
        total += float(loss.detach()) * input_tensor.shape[0]
        count += input_tensor.shape[0]
    if count == 0:
        raise ValueError("data loader is empty")
    return total / count


def train_classifier(
    model: nn.Module,
    train_data: Any,
    train_targets: Any | None = None,
    validation_data: Any | None = None,
    validation_targets: Any | None = None,
    config: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    validation_groups: Any | None = None,
    section: str = "decoder",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    values = _section(config, section)
    seed = int(values.get("seed", 42))
    set_deterministic(seed, bool(values.get("deterministic", True)))
    resolved_device = resolve_device(device if device is not None else values.get("device"))
    if validation_data is None:
        training_dataset, validation_dataset = split_dataset(
            train_data,
            targets=train_targets,
            validation_fraction=float(values.get("validation_fraction", 0.1)),
            seed=seed,
            groups=validation_groups,
        )
    else:
        training_dataset = as_dataset(train_data, train_targets)
        validation_dataset = as_dataset(validation_data, validation_targets)
    training_targets_array = _targets(training_dataset).astype(np.int64, copy=False)
    options = _loader_options(values, resolved_device)
    training_loader = make_data_loader(
        training_dataset,
        batch_size=options["batch_size"],
        shuffle=True,
        seed=seed,
        num_workers=options["num_workers"],
        pin_memory=options["pin_memory"],
    )
    validation_loader = make_data_loader(
        validation_dataset,
        batch_size=options["batch_size"],
        seed=seed,
        num_workers=options["num_workers"],
        pin_memory=options["pin_memory"],
    )
    model.to(resolved_device)
    optimizer, scheduler = _components(model, values)
    criterion = _classifier_criterion(model, training_targets_array, values, resolved_device)
    max_epochs = int(values.get("max_epochs", values.get("epochs", 100)))
    patience = int(values.get("early_stopping_patience", 15))
    min_delta = float(values.get("min_delta", 0.0))
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and early stopping patience must be positive")
    history: dict[str, Any] = {
        "train_loss": [],
        "validation_loss": [],
        "validation_balanced_accuracy": [],
        "learning_rate": [],
        "seed": seed,
        "device": str(resolved_device),
        "training_samples": len(training_dataset),
        "validation_samples": len(validation_dataset),
    }
    best_state = _cpu_state(model)
    best_optimizer = copy.deepcopy(optimizer.state_dict())
    best_scheduler = copy.deepcopy(scheduler.state_dict())
    best_loss = float("inf")
    best_balanced_accuracy = float("-inf")
    best_epoch = -1
    stale = 0
    for epoch in range(max_epochs):
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
        train_loss = _classifier_epoch(
            model,
            training_loader,
            resolved_device,
            criterion,
            optimizer,
        )
        with torch.no_grad():
            validation_loss = _classifier_epoch(
                model,
                validation_loader,
                resolved_device,
                criterion,
                None,
            )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        epoch_prediction = predict_probabilities(
            model,
            validation_dataset,
            batch_size=options["batch_size"],
            device=resolved_device,
            num_workers=options["num_workers"],
        )
        validation_y = _targets(validation_dataset).astype(np.int64, copy=False)
        if bool(getattr(model, "binary", True)):
            epoch_metrics = binary_classification_metrics(
                validation_y,
                epoch_prediction["probabilities"],
                0.5,
            )
        else:
            epoch_metrics = multiclass_classification_metrics(
                validation_y,
                epoch_prediction["probabilities"],
            )
        validation_balanced_accuracy = float(epoch_metrics["balanced_accuracy"])
        history["validation_balanced_accuracy"].append(validation_balanced_accuracy)
        improved = validation_balanced_accuracy > best_balanced_accuracy + min_delta
        if improved:
            best_loss = validation_loss
            best_balanced_accuracy = validation_balanced_accuracy
            best_epoch = epoch
            stale = 0
            best_state = _cpu_state(model)
        else:
            stale += 1
        scheduler.step(validation_loss)
        if improved:
            best_optimizer = copy.deepcopy(optimizer.state_dict())
            best_scheduler = copy.deepcopy(scheduler.state_dict())
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    optimizer.load_state_dict(best_optimizer)
    scheduler.load_state_dict(best_scheduler)
    model.to(resolved_device)
    validation_prediction = predict_probabilities(
        model,
        validation_dataset,
        batch_size=options["batch_size"],
        device=resolved_device,
        num_workers=options["num_workers"],
    )
    decision_setting = str(values.get("decision_threshold", "youden_j")).lower()
    if bool(getattr(model, "binary", True)):
        validation_y = _targets(validation_dataset).astype(np.int64, copy=False)
        decision_threshold = (
            youden_threshold(validation_y, validation_prediction["probabilities"])
            if decision_setting in {"youden", "youden_j"}
            else float(values.get("decision_threshold", 0.5))
        )
        validation_metrics = binary_classification_metrics(
            validation_y,
            validation_prediction["probabilities"],
            decision_threshold,
        )
        history["decision_threshold"] = decision_threshold
        history["selected_validation_balanced_accuracy"] = validation_metrics[
            "balanced_accuracy"
        ]
        history["selected_validation_roc_auc"] = validation_metrics["roc_auc"]
    history.update(
        {
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "best_validation_balanced_accuracy": best_balanced_accuracy,
            "epochs_ran": len(history["train_loss"]),
            "stopped_early": len(history["train_loss"]) < max_epochs,
        }
    )
    if checkpoint_path is not None:
        saved = save_checkpoint(
            checkpoint_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=best_epoch,
            history=history,
            metadata=metadata,
        )
        history["checkpoint"] = str(saved)
    return history


def train_baseline(
    model: nn.Module,
    train_data: Any,
    train_targets: Any | None = None,
    validation_data: Any | None = None,
    validation_targets: Any | None = None,
    config: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    validation_groups: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return train_classifier(
        model,
        train_data,
        train_targets=train_targets,
        validation_data=validation_data,
        validation_targets=validation_targets,
        config=config,
        device=device,
        checkpoint_path=checkpoint_path,
        validation_groups=validation_groups,
        section="baselines",
        metadata=metadata,
    )


def predict_probabilities(
    model: nn.Module,
    data: Any,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    num_workers: int = 0,
) -> dict[str, np.ndarray]:
    resolved_device = resolve_device(device)
    loader = make_data_loader(
        data,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=resolved_device.type == "cuda",
    )
    model.to(resolved_device)
    was_training = model.training
    model.eval()
    binary = bool(getattr(model, "binary", True))
    logits_output: list[np.ndarray] = []
    probability_output: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            inputs, _, _ = _unpack(batch)
            input_tensor = torch.as_tensor(inputs, dtype=torch.float32, device=resolved_device)
            logits = model(input_tensor)
            probabilities = (
                torch.sigmoid(logits).reshape(-1)
                if binary
                else torch.softmax(logits, dim=1)
            )
            logits_output.append(logits.detach().cpu().numpy())
            probability_output.append(probabilities.detach().cpu().numpy())
    model.train(was_training)
    if not logits_output:
        width = 1 if binary else int(getattr(model, "num_classes", 2))
        probabilities_shape = (0,) if binary else (0, width)
        return {
            "logits": np.empty((0, width), dtype=np.float32),
            "probabilities": np.empty(probabilities_shape, dtype=np.float32),
            "predictions": np.empty(0, dtype=np.int64),
        }
    logits_array = np.concatenate(logits_output)
    probabilities_array = np.concatenate(probability_output)
    predictions = (
        (probabilities_array >= 0.5).astype(np.int64)
        if binary
        else probabilities_array.argmax(axis=1).astype(np.int64)
    )
    return {
        "logits": logits_array,
        "probabilities": probabilities_array,
        "predictions": predictions,
    }


def reconstruct(
    model: DualCNNTransformerAutoencoder,
    data: Any,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    resolved_device = resolve_device(device)
    loader = make_data_loader(
        data,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=resolved_device.type == "cuda",
    )
    model.to(resolved_device)
    was_training = model.training
    model.eval()
    output: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            inputs, _, mask = _unpack(batch)
            input_tensor = torch.as_tensor(inputs, dtype=torch.float32, device=resolved_device)
            mask_tensor = None if mask is None else torch.as_tensor(mask, dtype=torch.bool, device=resolved_device)
            reconstruction = model(input_tensor, key_padding_mask=mask_tensor)
            if not isinstance(reconstruction, Tensor):
                raise TypeError("autoencoder returned an invalid value")
            output.append(reconstruction.cpu().numpy())
    model.train(was_training)
    return (
        np.concatenate(output)
        if output
        else np.empty((0, model.window_size, model.input_channels), dtype=np.float32)
    )


def extract_latent(
    model: DualCNNTransformerAutoencoder,
    data: Any,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    num_workers: int = 0,
    storage_dtype: str | np.dtype[Any] = np.float32,
) -> dict[str, np.ndarray]:
    resolved_device = resolve_device(device)
    loader = make_data_loader(
        data,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=resolved_device.type == "cuda",
    )
    model.to(resolved_device)
    was_training = model.training
    model.eval()
    maps: list[np.ndarray] = []
    vectors: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            inputs, _, mask = _unpack(batch)
            input_tensor = torch.as_tensor(inputs, dtype=torch.float32, device=resolved_device)
            mask_tensor = None if mask is None else torch.as_tensor(mask, dtype=torch.bool, device=resolved_device)
            latent = model.encode(input_tensor, key_padding_mask=mask_tensor)
            if mask_tensor is None:
                vector = latent.mean(dim=1)
            else:
                valid = (~mask_tensor).to(latent.dtype).unsqueeze(-1)
                vector = (latent * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
            vector = nn.functional.normalize(vector, p=2, dim=1)
            maps.append(latent.cpu().numpy())
            vectors.append(vector.cpu().numpy())
    model.train(was_training)
    dtype = np.dtype(storage_dtype)
    return {
        "latent_maps": (
            np.concatenate(maps).astype(dtype, copy=False)
            if maps
            else np.empty((0, model.window_size, model.d_model), dtype=dtype)
        ),
        "semantic_vectors": (
            np.concatenate(vectors).astype(np.float32, copy=False)
            if vectors
            else np.empty((0, model.d_model), dtype=np.float32)
        ),
    }


def extract_latent_maps(
    model: DualCNNTransformerAutoencoder,
    data: Any,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    storage_dtype: str | np.dtype[Any] = np.float32,
) -> np.ndarray:
    return extract_latent(
        model,
        data,
        batch_size=batch_size,
        device=device,
        storage_dtype=storage_dtype,
    )["latent_maps"]


def extract_latent_vectors(
    model: DualCNNTransformerAutoencoder,
    data: Any,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    num_workers: int = 0,
) -> np.ndarray:
    resolved_device = resolve_device(device)
    loader = make_data_loader(
        data,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=resolved_device.type == "cuda",
    )
    model.to(resolved_device)
    was_training = model.training
    model.eval()
    vectors: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            inputs, _, mask = _unpack(batch)
            input_tensor = torch.as_tensor(inputs, dtype=torch.float32, device=resolved_device)
            mask_tensor = None if mask is None else torch.as_tensor(mask, dtype=torch.bool, device=resolved_device)
            latent = model.encode(input_tensor, key_padding_mask=mask_tensor)
            if mask_tensor is None:
                vector = latent.mean(dim=1)
            else:
                valid = (~mask_tensor).to(latent.dtype).unsqueeze(-1)
                vector = (latent * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
            vectors.append(nn.functional.normalize(vector, p=2, dim=1).cpu().numpy())
    model.train(was_training)
    return (
        np.concatenate(vectors).astype(np.float32, copy=False)
        if vectors
        else np.empty((0, model.d_model), dtype=np.float32)
    )
