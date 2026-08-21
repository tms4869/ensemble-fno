from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .data import make_loader
    from .models import DirectFNOMetaLearner, build_fno, trainable_parameter_count
except ImportError:
    from data import make_loader
    from models import DirectFNOMetaLearner, build_fno, trainable_parameter_count


PROTOCOL_VERSION = "disjoint-64-16-16-4-v1"


def relative_l2_per_sample(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-8):
    difference = (prediction - target).reshape(prediction.shape[0], -1)
    reference = target.reshape(target.shape[0], -1)
    return torch.linalg.vector_norm(difference, dim=1) / torch.linalg.vector_norm(
        reference, dim=1
    ).clamp_min(eps)


def cpu_state_dict(model: nn.Module) -> dict[str, Any]:
    return {
        name: value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value)
        for name, value in model.state_dict().items()
        if name != "_metadata"
    }


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalized_prediction(prediction, normalized_y):
    """Keep predictions and targets entirely in normalized space."""
    return prediction, normalized_y


@torch.no_grad()
def evaluate_single_model(model, dataset, data_processor, device, batch_size: int):
    loader = make_loader(dataset, batch_size, False, device)
    model.eval()
    data_processor.eval()
    errors: list[torch.Tensor] = []
    for raw in loader:
        processed = data_processor.preprocess(raw, batched=True)
        x, y = processed["x"], processed["y"]
        prediction, truth = normalized_prediction(model(x), y)
        errors.append(relative_l2_per_sample(prediction, truth).cpu())
    values = torch.cat(errors)
    return float(values.mean()), values.numpy()


def train_candidate(
    index: int,
    config: dict[str, Any],
    train_dataset,
    selection_dataset,
    data_processor,
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    device: torch.device,
    batch_size: int,
    epochs: int,
    seed: int,
    checkpoint_path: Path,
) -> dict[str, Any]:
    model = build_fno(config, int(input_shape[0]), int(output_shape[0])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs))
    loader = make_loader(train_dataset, batch_size, True, device, seed)
    data_processor.train()
    history: list[float] = []
    for epoch in range(int(epochs)):
        model.train()
        total, seen = 0.0, 0
        for raw in loader:
            processed = data_processor.preprocess(raw, batched=True)
            x, y = processed["x"], processed["y"]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = relative_l2_per_sample(prediction, y).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * x.shape[0]
            seen += x.shape[0]
        scheduler.step()
        history.append(total / max(seen, 1))
        print(f"[BASE {index + 1:03d}] epoch {epoch + 1:03d}/{epochs:03d}, loss={history[-1]:.6f}")
    selection_error, _ = evaluate_single_model(
        model, selection_dataset, data_processor, device, batch_size
    )
    record = {
        "protocol_version": PROTOCOL_VERSION,
        "candidate_index": int(index),
        "config": dict(config),
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "selection_relative_l2": float(selection_error),
        "parameter_count": int(trainable_parameter_count(model)),
        "history": history,
        "seed": int(seed),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**record, "model_state_dict": cpu_state_dict(model)}, checkpoint_path)
    record["checkpoint_path"] = str(checkpoint_path.resolve())
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def load_candidate_model(record: dict[str, Any], device: torch.device) -> nn.Module:
    checkpoint = torch.load(record["checkpoint_path"], map_location="cpu", weights_only=False)
    model = build_fno(
        checkpoint["config"],
        int(checkpoint["input_shape"][0]),
        int(checkpoint["output_shape"][0]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.requires_grad_(False)
    return model.to(device)


@torch.no_grad()
def generate_normalized_features(
    models: Sequence[nn.Module],
    dataset,
    data_processor,
    device: torch.device,
    batch_size: int,
    cache_dtype: torch.dtype = torch.float16,
):
    loader = make_loader(dataset, batch_size, False, device)
    feature_batches, target_batches = [], []
    data_processor.eval()
    for raw in loader:
        processed = data_processor.preprocess(raw, batched=True)
        x, y = processed["x"], processed["y"]
        predictions = []
        normalized_truth = None
        for model in models:
            prediction, truth = normalized_prediction(model(x), y)
            predictions.append(prediction)
            normalized_truth = truth
        feature_batches.append(torch.cat(predictions, dim=1).to(cache_dtype).cpu())
        target_batches.append(normalized_truth.float().cpu())
    return torch.cat(feature_batches), torch.cat(target_batches)


def fit_simplex_weights(features: torch.Tensor, targets: torch.Tensor, steps: int = 300):
    k = int(features.shape[1])
    logits = torch.zeros(k, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=0.08)
    x = features.float()
    y = targets.float()
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        weights = torch.softmax(logits, dim=0)
        shape = [1, k] + [1] * (x.ndim - 2)
        prediction = (x * weights.view(*shape)).sum(dim=1, keepdim=True)
        loss = relative_l2_per_sample(prediction, y).mean()
        loss.backward()
        optimizer.step()
    return torch.softmax(logits.detach(), dim=0)


@torch.no_grad()
def meta_validation_error(model, features, targets, device, batch_size: int) -> float:
    loader = DataLoader(TensorDataset(features, targets), batch_size=batch_size, shuffle=False)
    errors = []
    model.eval()
    for x, y in loader:
        errors.append(relative_l2_per_sample(model(x.float().to(device)), y.to(device)).cpu())
    return float(torch.cat(errors).mean())


def train_meta_learner(
    config: dict[str, Any],
    train_features: torch.Tensor,
    train_targets: torch.Tensor,
    validation_features: torch.Tensor,
    validation_targets: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
):
    torch.manual_seed(seed)
    model = DirectFNOMetaLearner(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs))
    loader = DataLoader(
        TensorDataset(train_features, train_targets),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_error, best_epoch, best_state = float("inf"), -1, None
    for epoch in range(int(epochs)):
        model.train()
        for x, y in loader:
            x, y = x.float().to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = relative_l2_per_sample(model(x), y).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        value = meta_validation_error(
            model, validation_features, validation_targets, device, batch_size
        )
        print(f"[META K={config['in_channels']}] epoch {epoch + 1:03d}/{epochs:03d}, val={value:.6f}")
        if value < best_error:
            best_error, best_epoch, best_state = value, epoch + 1, cpu_state_dict(model)
    model.load_state_dict(best_state)
    return model, best_error, best_epoch


@torch.no_grad()
def evaluate_cached_methods(
    features: torch.Tensor,
    targets: torch.Tensor,
    meta_models: dict[int, nn.Module],
    weights_by_k: dict[int, torch.Tensor],
    device: torch.device,
):
    results: list[dict[str, Any]] = []
    best = features[:, :1].float()
    for k, meta_model in sorted(meta_models.items()):
        member = features[:, :k].float()
        equal = member.mean(dim=1, keepdim=True)
        shape = [1, k] + [1] * (member.ndim - 2)
        weighted = (member * weights_by_k[k].view(*shape)).sum(dim=1, keepdim=True)
        stacking = meta_model(member.to(device)).cpu()
        methods = {"stacking": stacking, "weighted_average": weighted, "equal_average": equal}
        for method, prediction in methods.items():
            values = relative_l2_per_sample(prediction, targets).numpy()
            results.append({"k": k, "method": method, "mean_relative_l2": float(values.mean())})
    best_values = relative_l2_per_sample(best, targets).numpy()
    results.append({"k": 1, "method": "best_single", "mean_relative_l2": float(best_values.mean())})
    return results
