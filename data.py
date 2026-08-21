from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


@dataclass(frozen=True)
class TaskConfig:
    name: str
    resolution: int
    n_train: int
    n_test: int
    per_model_train: int
    sample_index: int
    data_root: Path

    def serializable(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data_root"] = str(self.data_root)
        return payload


ROOT = Path(__file__).resolve().parent
TASKS: dict[str, TaskConfig] = {
    "burgers": TaskConfig("burgers", 16, 800, 400, 200, 139, ROOT / "data" / "burgers"),
    "darcy": TaskConfig("darcy", 128, 5000, 1000, 500, 278, ROOT / "data" / "darcy"),
    "ns": TaskConfig("ns", 128, 10000, 2000, 1000, 556, ROOT / "data" / "ns"),
}

# Final sealed-test protocol used by the paper.
FINAL_EVALUATION_SAMPLES = 100
FINAL_EVALUATION_SEED = 45


def canonical_task_name(name: str) -> str:
    aliases = {
        "burger": "burgers",
        "burgers": "burgers",
        "navier-stokes": "ns",
        "navier_stokes": "ns",
        "navierstokes": "ns",
    }
    result = aliases.get(name.strip().lower(), name.strip().lower())
    if result not in TASKS:
        raise ValueError(f"Unknown task {name!r}; choose burgers, darcy, or ns.")
    return result


def get_task_config(
    name: str,
    data_root: str | Path | None = None,
    resolution: int | None = None,
) -> TaskConfig:
    task = TASKS[canonical_task_name(name)]
    if data_root is not None:
        task = replace(task, data_root=Path(data_root))
    if resolution is not None:
        task = replace(task, resolution=int(resolution))
    if task.name in {"darcy", "ns"} and task.resolution != 128:
        raise ValueError(f"{task.name} uses the native 128x128 benchmark in this study.")
    return task


def _native_data_root(task: TaskConfig) -> Path:
    if task.name == "burgers":
        return task.data_root
    prefix = "darcy" if task.name == "darcy" else "nsforcing"
    names = (f"{prefix}_train_{task.resolution}.pt", f"{prefix}_test_{task.resolution}.pt")
    for candidate in (task.data_root, task.data_root / ""):
        if all((candidate / name).is_file() for name in names):
            return candidate
    return task.data_root


def load_task_dataset(task: TaskConfig, batch_size: int, download: bool = False):
    try:
        from neuralop.data.datasets import Burgers1dTimeDataset, DarcyDataset, NavierStokesDataset
    except ImportError as exc:
        raise ImportError("Install neuraloperator before loading the benchmark data.") from exc

    common = dict(
        root_dir=_native_data_root(task),
        n_train=task.n_train,
        n_tests=[task.n_test],
        batch_size=int(batch_size),
        test_batch_sizes=[int(batch_size)],
        train_resolution=task.resolution,
        test_resolutions=[task.resolution],
    )
    if task.name == "burgers":
        dataset = Burgers1dTimeDataset(**common)
    elif task.name == "darcy":
        dataset = DarcyDataset(
            **common,
            encode_input=False,
            encode_output=True,
            encoding="channel-wise",
            download=download,
        )
    else:
        dataset = NavierStokesDataset(
            **common,
            encode_input=False,
            encode_output=True,
            encoding="channel-wise",
            download=download,
        )
    return dataset.train_db, dataset.test_dbs[task.resolution], dataset.data_processor


def split_dataset(dataset: Dataset, ratio: float, seed: int) -> tuple[Subset, Subset]:
    indices = np.random.default_rng(seed).permutation(len(dataset))
    split = int(round(len(dataset) * float(ratio)))
    return Subset(dataset, indices[:split].tolist()), Subset(dataset, indices[split:].tolist())


def leak_free_splits(dataset: Dataset, seed: int) -> tuple[Subset, Subset, Subset, Subset]:
    """Return mutually exclusive 64/16/16/4 development subsets."""
    base_development, meta_development = split_dataset(dataset, 0.8, seed)
    base_train, base_selection = split_dataset(base_development, 0.8, seed + 1)
    meta_train, meta_validation = split_dataset(meta_development, 0.8, seed + 2)
    return base_train, base_selection, meta_train, meta_validation


def random_subset(dataset: Dataset, n_samples: int, seed: int) -> Subset:
    count = min(int(n_samples), len(dataset))
    indices = np.random.default_rng(seed).choice(len(dataset), count, replace=False)
    return Subset(dataset, indices.tolist())


def fixed_evaluation_indices(
    n_test: int,
    n_samples: int = FINAL_EVALUATION_SAMPLES,
    seed: int = FINAL_EVALUATION_SEED,
) -> np.ndarray:
    """Return one deterministic sealed-test subset shared by all final methods."""
    n_test = int(n_test)
    count = min(int(n_samples), n_test)
    if n_test <= 0 or count <= 0:
        raise ValueError("The sealed test set and requested evaluation size must be positive.")
    return np.random.default_rng(int(seed)).choice(n_test, count, replace=False)


def fixed_evaluation_subset(
    dataset: Dataset,
    n_samples: int = FINAL_EVALUATION_SAMPLES,
    seed: int = FINAL_EVALUATION_SEED,
) -> tuple[Subset, np.ndarray]:
    """Construct the fixed sealed-test subset and return its original test indices."""
    indices = fixed_evaluation_indices(len(dataset), n_samples=n_samples, seed=seed)
    return Subset(dataset, indices.tolist()), indices


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    seed: int | None = None,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        pin_memory=device.type == "cuda",
        num_workers=0,
        generator=generator,
    )


def infer_processed_shapes(dataset: Dataset, data_processor, device: torch.device):
    loader = make_loader(dataset, 1, False, device)
    previous = data_processor.training
    data_processor.train()
    processed = data_processor.preprocess(next(iter(loader)), batched=True)
    data_processor.train(previous)
    return tuple(processed["x"].shape[1:]), tuple(processed["y"].shape[1:])


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
