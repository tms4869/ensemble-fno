from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

try:
    from .data import (
        get_task_config,
        infer_processed_shapes,
        leak_free_splits,
        load_task_dataset,
        random_subset,
        seed_everything,
    )
    from .models import meta_config, sample_base_config, trainable_parameter_count
    from .training import (
        PROTOCOL_VERSION,
        cpu_state_dict,
        fit_simplex_weights,
        generate_normalized_features,
        load_candidate_model,
        save_json,
        train_candidate,
        train_meta_learner,
    )
except ImportError:
    from data import (
        get_task_config,
        infer_processed_shapes,
        leak_free_splits,
        load_task_dataset,
        random_subset,
        seed_everything,
    )
    from models import meta_config, sample_base_config, trainable_parameter_count
    from training import (
        PROTOCOL_VERSION,
        cpu_state_dict,
        fit_simplex_weights,
        generate_normalized_features,
        load_candidate_model,
        save_json,
        train_candidate,
        train_meta_learner,
    )


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified homogeneous FNO ensemble pipeline")
    parser.add_argument("--task", choices=["burgers", "darcy", "ns"], default="burgers")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--n-candidates", type=int, default=100)
    parser.add_argument("--top-save", type=int, default=30)
    parser.add_argument("--k-values", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--base-epochs", type=int, default=10)
    parser.add_argument("--meta-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--meta-batch-size", type=int, default=32)
    parser.add_argument("--per-model-train", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--candidates-only", action="store_true")
    parser.add_argument("--ensemble-only", action="store_true")
    parser.add_argument("--cache-dtype", choices=["float16", "float32"], default="float16")
    args = parser.parse_args()
    if args.candidates_only and args.ensemble_only:
        parser.error("--candidates-only and --ensemble-only cannot be combined.")
    if max(args.k_values) > args.top_save:
        parser.error("The largest K cannot exceed --top-save.")
    if args.top_save > args.n_candidates:
        parser.error("--top-save cannot exceed --n-candidates.")
    return args


def default_run_dir(task: str) -> Path:
    return ROOT / "outputs" / task


def candidate_records(run_dir: Path) -> list[dict]:
    records = []
    for path in sorted((run_dir / "candidates").glob("candidate_*.pth")):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        record = {key: value for key, value in payload.items() if key != "model_state_dict"}
        record["checkpoint_path"] = str(path.resolve())
        records.append(record)
    return records


def main() -> Path:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = get_task_config(args.task, args.data_root, args.resolution)
    run_dir = (args.run_dir or default_run_dir(task.name)).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    train_dataset, sealed_test_dataset, data_processor = load_task_dataset(
        task, args.batch_size, args.download
    )
    data_processor = data_processor.to(device)
    base_train, base_selection, meta_train, meta_validation = leak_free_splits(
        train_dataset, args.seed
    )
    input_shape, output_shape = infer_processed_shapes(base_train, data_processor, device)
    split_report = {
        "base_train": len(base_train),
        "base_selection": len(base_selection),
        "meta_train": len(meta_train),
        "meta_validation": len(meta_validation),
        "sealed_test": len(sealed_test_dataset),
    }
    print(f"Task={task.name}, device={device}, splits={split_report}")

    records = {(int(record["candidate_index"])): record for record in candidate_records(run_dir)}
    if not args.ensemble_only:
        for index in range(args.n_candidates):
            if index in records:
                print(f"[RESUME] base {index + 1:03d}, selection={records[index]['selection_relative_l2']:.6f}")
                continue
            rng = random.Random(args.seed + 1000 * index)
            config = sample_base_config(input_shape, rng)
            subset = random_subset(
                base_train,
                args.per_model_train or task.per_model_train,
                args.seed + index,
            )
            path = run_dir / "candidates" / f"candidate_{index:03d}.pth"
            records[index] = train_candidate(
                index,
                config,
                subset,
                base_selection,
                data_processor,
                input_shape,
                output_shape,
                device,
                args.batch_size,
                args.base_epochs,
                args.seed + index,
                path,
            )
    ranked = sorted(records.values(), key=lambda record: record["selection_relative_l2"])
    if len(ranked) < args.top_save:
        raise RuntimeError(f"Found {len(ranked)} candidates but need {args.top_save}.")
    selected = ranked[: args.top_save]
    median = ranked[(len(ranked) - 1) // 2]
    save_json(
        run_dir / "candidate_manifest.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "task": task.serializable(),
            "splits": split_report,
            "candidates": ranked,
            "selected_indices": [record["candidate_index"] for record in selected],
            "median_index": median["candidate_index"],
        },
    )
    torch.save(
        {
            "protocol_version": PROTOCOL_VERSION,
            "task": task.serializable(),
            "splits": split_report,
            "selected_records": selected,
            "median_record": median,
        },
        run_dir / "base_pool_top30.pth",
    )
    if args.candidates_only:
        return run_dir

    models = [load_candidate_model(record, device) for record in selected]
    cache_dtype = torch.float16 if args.cache_dtype == "float16" else torch.float32
    selection_x, selection_y = generate_normalized_features(
        models, base_selection, data_processor, device, args.batch_size, cache_dtype
    )
    meta_train_x, meta_train_y = generate_normalized_features(
        models, meta_train, data_processor, device, args.batch_size, cache_dtype
    )
    meta_val_x, meta_val_y = generate_normalized_features(
        models, meta_validation, data_processor, device, args.batch_size, cache_dtype
    )
    meta_models, weights_by_k = {}, {}
    for k in sorted(set(args.k_values)):
        weights = fit_simplex_weights(selection_x[:, :k], selection_y)
        config = meta_config(k, input_shape[1:])
        model, validation_error, best_epoch = train_meta_learner(
            config,
            meta_train_x[:, :k],
            meta_train_y,
            meta_val_x[:, :k],
            meta_val_y,
            device,
            args.meta_epochs,
            args.meta_batch_size,
            args.seed + k,
        )
        meta_models[k], weights_by_k[k] = model, weights
        torch.save(
            {
                "protocol_version": PROTOCOL_VERSION,
                "task": task.serializable(),
                "k": k,
                "selected_records": selected[:k],
                "median_record": median,
                "weights": weights,
                "meta_config": config,
                "meta_state_dict": cpu_state_dict(model),
                "meta_parameter_count": trainable_parameter_count(model),
                "best_meta_epoch": best_epoch,
                "meta_validation_relative_l2": validation_error,
                "sealed_test_evaluated": False,
            },
            run_dir / f"ensemble_k{k}.pth",
        )

    print(
        "Development complete. No sealed-test predictions or test metrics were computed. "
        "Run evaluate.py only after all model-development choices are frozen."
    )
    return run_dir


if __name__ == "__main__":
    main()
