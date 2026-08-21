from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

try:
    from .data import (
        FINAL_EVALUATION_SAMPLES,
        FINAL_EVALUATION_SEED,
        fixed_evaluation_indices,
        get_task_config,
        load_task_dataset,
        make_loader,
        seed_everything,
    )
    from .models import DirectFNOMetaLearner
    from .training import (
        PROTOCOL_VERSION,
        load_candidate_model,
        normalized_prediction,
        relative_l2_per_sample,
    )
except ImportError:
    from data import (
        FINAL_EVALUATION_SAMPLES,
        FINAL_EVALUATION_SEED,
        fixed_evaluation_indices,
        get_task_config,
        load_task_dataset,
        make_loader,
        seed_everything,
    )
    from models import DirectFNOMetaLearner
    from training import (
        PROTOCOL_VERSION,
        load_candidate_model,
        normalized_prediction,
        relative_l2_per_sample,
    )


ROOT = Path(__file__).resolve().parent
METHODS = ("stacking", "weighted_average", "equal_average", "best_single", "median_single")
INPUT_NOISE_LEVELS = (0, 10, 20, 30, 40, 50)
PARAMETER_NOISE_LEVELS = (0, 5, 10, 15, 20, 25)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one unified FNO ensemble checkpoint")
    parser.add_argument("--task", choices=["burgers", "darcy", "ns"], default="burgers")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--seed", type=int, default=FINAL_EVALUATION_SEED)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=FINAL_EVALUATION_SAMPLES,
        help="Fixed sealed-test sample count for final accuracy evaluation (paper default: 100).",
    )
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument(
        "--robustness-samples",
        type=int,
        default=None,
        help="Optional subset of the fixed evaluation indices; default uses the same 100 samples.",
    )
    parser.add_argument("--trials", type=int, default=3)
    return parser.parse_args()


def _checkpoint_path(args) -> Path:
    return (args.checkpoint or ROOT / "outputs" / args.task / f"ensemble_k{args.k}.pth").resolve()


def _repair_record_path(record: dict, run_dir: Path) -> dict:
    fixed = dict(record)
    path = Path(fixed["checkpoint_path"])
    if not path.exists():
        path = run_dir / "candidates" / f"candidate_{int(fixed['candidate_index']):03d}.pth"
    fixed["checkpoint_path"] = str(path.resolve())
    return fixed


def load_system(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("Legacy or incompatible checkpoint; rerun pipeline.py with the unified code.")
    records = [_repair_record_path(record, checkpoint_path.parent) for record in checkpoint["selected_records"]]
    median_record = _repair_record_path(checkpoint["median_record"], checkpoint_path.parent)
    models = [load_candidate_model(record, device) for record in records]
    median = load_candidate_model(median_record, device)
    meta = DirectFNOMetaLearner(checkpoint["meta_config"]).to(device)
    meta.load_state_dict(checkpoint["meta_state_dict"])
    meta.eval().requires_grad_(False)
    return checkpoint, models, median, meta, checkpoint["weights"].float().to(device)


@torch.no_grad()
def predict_methods(models, median, meta, weights, x, y, data_processor):
    normalized = []
    truth = None
    for model in models:
        prediction, truth = normalized_prediction(model(x), y)
        normalized.append(prediction)
    members = torch.cat(normalized, dim=1)
    shape = [1, len(models)] + [1] * (members.ndim - 2)
    predictions = {
        "stacking": meta(members),
        "weighted_average": (members * weights.view(*shape)).sum(dim=1, keepdim=True),
        "equal_average": members.mean(dim=1, keepdim=True),
        "best_single": members[:, :1],
    }
    predictions["median_single"], _ = normalized_prediction(median(x), y)
    return predictions, truth



@torch.no_grad()
def evaluate_fixed_subset(
    task,
    subset,
    original_indices,
    models,
    median,
    meta,
    weights,
    data_processor,
    device,
    batch_size: int,
):
    """Evaluate all five methods on exactly the same fixed sealed-test samples."""
    loader = make_loader(subset, batch_size, False, device)
    values = {name: [] for name in METHODS}
    sample_rows = []
    offset = 0
    data_processor.eval()
    for raw in loader:
        processed = data_processor.preprocess(raw, batched=True)
        predictions, truth = predict_methods(
            models, median, meta, weights, processed["x"], processed["y"], data_processor
        )
        batch_size_now = int(truth.shape[0])
        batch_indices = original_indices[offset : offset + batch_size_now]
        for name in METHODS:
            batch_errors = relative_l2_per_sample(predictions[name], truth).cpu().numpy()
            values[name].extend(batch_errors.tolist())
            for test_index, error in zip(batch_indices, batch_errors):
                sample_rows.append(
                    {
                        "task": task.name,
                        "test_index": int(test_index),
                        "method": name,
                        "relative_l2": float(error),
                    }
                )
        offset += batch_size_now

    summary_rows = []
    for name in METHODS:
        array = np.asarray(values[name], dtype=float)
        summary_rows.append(
            {
                "task": task.name,
                "method": name,
                "n_test_samples": int(array.size),
                "mean_relative_l2": float(array.mean()),
                "std_relative_l2_across_samples": float(array.std(ddof=1)) if array.size > 1 else 0.0,
                "median_relative_l2": float(np.median(array)),
            }
        )
    return summary_rows, sample_rows


def save_csv_rows(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _field(array: torch.Tensor) -> np.ndarray:
    value = array.detach().cpu().squeeze().numpy()
    if value.ndim == 1:
        value = np.tile(value[None, :], (17, 1))
    return value


def save_visualization(path: Path, task_name: str, sample_index: int, input_field, truth, predictions):
    import matplotlib.pyplot as plt

    labels = {
        "stacking": "Stacking",
        "weighted_average": "Weighted average",
        "equal_average": "Equal average",
        "best_single": "Best single",
        "median_single": "Median single",
    }
    figure, axes = plt.subplots(3, 5, figsize=(16, 9), constrained_layout=True)
    for axis in axes[0]:
        axis.axis("off")
    image = axes[0, 0].imshow(_field(input_field), cmap="turbo", aspect="auto")
    axes[0, 0].set_title("Input field")
    axes[0, 0].axis("on")
    figure.colorbar(image, ax=axes[0, 0], fraction=0.046)
    image = axes[0, 1].imshow(_field(truth), cmap="turbo", aspect="auto")
    axes[0, 1].set_title("Ground truth")
    axes[0, 1].axis("on")
    figure.colorbar(image, ax=axes[0, 1], fraction=0.046)
    truth_np = _field(truth)
    prediction_arrays = {name: _field(value) for name, value in predictions.items()}
    vmin = min(float(truth_np.min()), *(float(value.min()) for value in prediction_arrays.values()))
    vmax = max(float(truth_np.max()), *(float(value.max()) for value in prediction_arrays.values()))
    emax = max(float(np.abs(value - truth_np).max()) for value in prediction_arrays.values())
    for column, name in enumerate(METHODS):
        error = float(relative_l2_per_sample(predictions[name], truth).mean())
        image = axes[1, column].imshow(
            prediction_arrays[name], cmap="turbo", aspect="auto", vmin=vmin, vmax=vmax
        )
        axes[1, column].set_title(f"{labels[name]}\nrelative L2={error:.5f}")
        figure.colorbar(image, ax=axes[1, column], fraction=0.046)
        image = axes[2, column].imshow(
            np.abs(prediction_arrays[name] - truth_np),
            cmap="Reds",
            aspect="auto",
            vmin=0,
            vmax=max(emax, 1e-12),
        )
        axes[2, column].set_title(f"|{labels[name]} - truth|")
        figure.colorbar(image, ax=axes[2, column], fraction=0.046)
    figure.suptitle(f"{task_name.upper()} homogeneous FNO ensemble (sample {sample_index})", fontsize=16)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def perturb_parameters(model, percent: float, generator: torch.Generator):
    """Tensor-scaled Gaussian parameter perturbation used in the paper."""
    with torch.no_grad():
        for parameter in model.parameters():
            scale = parameter.detach().float().std(unbiased=False).clamp_min(1e-12)
            noise = torch.randn(
                parameter.shape,
                device=parameter.device,
                dtype=parameter.dtype,
                generator=generator,
            )
            parameter.add_(noise * scale.to(parameter.dtype) * (float(percent) / 100.0))


def add_input_noise(x: torch.Tensor, percent: float, generator: torch.Generator) -> torch.Tensor:
    """Add per-sample Gaussian noise with std=(percent/100)*std(input field)."""
    if float(percent) == 0.0:
        return x
    spatial_dims = tuple(range(1, x.ndim))
    field_std = (
        x.detach()
        .float()
        .std(dim=spatial_dims, keepdim=True, unbiased=False)
        .clamp_min(1e-12)
        .to(x.dtype)
    )
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return x + noise * field_std * (float(percent) / 100.0)


def robustness_rows(
    task,
    subset,
    data_processor,
    checkpoint_path,
    device,
    args,
):
    """Mean is over trial means; error bars are std across repeated perturbation trials."""
    rows = []
    level_sets = {
        "input_noise": INPUT_NOISE_LEVELS,
        "parameter_noise": PARAMETER_NOISE_LEVELS,
    }

    for perturbation, levels in level_sets.items():
        for level in levels:
            per_method_trial_means = {name: [] for name in METHODS}
            for trial in range(args.trials):
                _, models, median, meta, weights = load_system(checkpoint_path, device)

                parameter_generator = torch.Generator(device=device).manual_seed(
                    args.seed + 200000 + 1000 * trial + int(level)
                )
                if perturbation == "parameter_noise" and level:
                    for model in [*models, median, meta]:
                        perturb_parameters(model, level, parameter_generator)

                input_generator = torch.Generator(device=device).manual_seed(
                    args.seed + 100000 + 1000 * trial + int(level)
                )
                trial_errors = {name: [] for name in METHODS}
                loader = make_loader(subset, args.batch_size, False, device)
                data_processor.eval()

                for raw in loader:
                    processed = data_processor.preprocess(raw, batched=True)
                    x, y = processed["x"], processed["y"]
                    if perturbation == "input_noise" and level:
                        x = add_input_noise(x, level, input_generator)
                    predictions, truth = predict_methods(
                        models, median, meta, weights, x, y, data_processor
                    )
                    for name in METHODS:
                        trial_errors[name].extend(
                            relative_l2_per_sample(predictions[name], truth).cpu().tolist()
                        )

                for name in METHODS:
                    per_method_trial_means[name].append(
                        float(np.mean(np.asarray(trial_errors[name], dtype=float)))
                    )

            for name in METHODS:
                trial_means = np.asarray(per_method_trial_means[name], dtype=float)
                rows.append(
                    {
                        "task": task.name,
                        "perturbation": perturbation,
                        "level_percent": int(level),
                        "method": name,
                        "n_test_samples": len(subset),
                        "n_trials": int(args.trials),
                        "mean_relative_l2": float(trial_means.mean()),
                        "std_relative_l2": (
                            float(trial_means.std(ddof=1)) if trial_means.size > 1 else 0.0
                        ),
                    }
                )
    return rows


def save_robustness(path: Path, rows: list[dict]):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, perturbation in zip(axes, ("input_noise", "parameter_noise")):
        for method in METHODS:
            selected = [row for row in rows if row["perturbation"] == perturbation and row["method"] == method]
            axis.errorbar(
                [row["level_percent"] for row in selected],
                [row["mean_relative_l2"] for row in selected],
                yerr=[row["std_relative_l2"] for row in selected],
                marker="o",
                label=method.replace("_", " "),
            )
        axis.set_xlabel("Perturbation level (%)")
        axis.set_ylabel("Mean relative L2")
        axis.set_title(perturbation.replace("_", " ").title())
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> Path:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = _checkpoint_path(args)
    checkpoint, models, median, meta, weights = load_system(checkpoint_path, device)
    task = get_task_config(
        checkpoint["task"]["name"],
        args.data_root or checkpoint["task"]["data_root"],
    )
    _, test_dataset, data_processor = load_task_dataset(
        task, args.batch_size, args.download
    )
    data_processor = data_processor.to(device)
    output_dir = (
        args.output_dir or checkpoint_path.parent / f"evaluation_k{checkpoint['k']}"
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation_indices = fixed_evaluation_indices(
        len(test_dataset),
        n_samples=args.eval_samples,
        seed=args.seed,
    )
    evaluation_subset = Subset(test_dataset, evaluation_indices.tolist())

    with (output_dir / "evaluation_indices.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["position", "test_index"])
        writer.writerows(enumerate(int(index) for index in evaluation_indices))

    summary_rows, sample_rows = evaluate_fixed_subset(
        task,
        evaluation_subset,
        evaluation_indices,
        models,
        median,
        meta,
        weights,
        data_processor,
        device,
        args.batch_size,
    )
    save_csv_rows(output_dir / "clean_summary.csv", summary_rows)
    save_csv_rows(output_dir / "clean_sample_errors.csv", sample_rows)

    sample_index = task.sample_index if args.sample_index is None else int(args.sample_index)
    sample_index = max(0, min(sample_index, len(test_dataset) - 1))
    raw = next(iter(make_loader(Subset(test_dataset, [sample_index]), 1, False, device)))
    data_processor.eval()
    processed = data_processor.preprocess(raw, batched=True)
    predictions, truth = predict_methods(
        models, median, meta, weights, processed["x"], processed["y"], data_processor
    )
    save_visualization(
        output_dir / "five_method_comparison.png",
        task.name,
        sample_index,
        processed["x"],
        truth,
        predictions,
    )

    if args.robustness:
        robustness_subset = evaluation_subset
        if args.robustness_samples is not None:
            count = min(int(args.robustness_samples), len(evaluation_indices))
            robustness_subset = Subset(
                test_dataset, evaluation_indices[:count].tolist()
            )
        rows = robustness_rows(
            task,
            robustness_subset,
            data_processor,
            checkpoint_path,
            device,
            args,
        )
        save_csv_rows(output_dir / "robustness.csv", rows)
        save_robustness(output_dir / "robustness.png", rows)

    print(
        f"Saved final evaluation to {output_dir} "
        f"using {len(evaluation_indices)} fixed sealed-test samples (seed={args.seed})."
    )
    return output_dir


if __name__ == "__main__":
    main()
