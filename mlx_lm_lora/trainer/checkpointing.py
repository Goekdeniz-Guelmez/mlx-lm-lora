"""Resumable training checkpoints shared by every trainer.

Each trainer only needs three calls, made on every rank:

* ``progress = resume_training(args, model, optimizer)`` before the training
  step is compiled; start the loop at ``progress.start_iteration`` and seed the
  loop counters from ``progress``.
* ``save_checkpoint(args, it, model=..., optimizer=..., ...)`` whenever
  ``it % args.steps_per_save == 0``.
* ``save_checkpoint(args, last_it, ..., final=True)`` after the loop.

A checkpoint directory holds the trainable parameters, the optimizer state
(including the learning-rate schedule step), the MLX and NumPy RNG states,
partially accumulated gradients and the loop counters.  ``state.json`` is
written last, so a directory without it is incomplete and is never loaded.

Under data-parallel training the weights and optimizer state are replicated,
so rank 0 writes them once; RNG state and locally accumulated gradients differ
per worker and are stored as ``rank_NNNNN.*`` files. A checkpoint must be
resumed with the same world size.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map_with_path, tree_unflatten
from tqdm import tqdm

CHECKPOINT_VERSION = 1
STATE_FILE = "state.json"
FINAL_CHECKPOINT_NAME = "final_training_checkpoint"


@dataclass
class TrainingProgress:
    """Loop counters restored from a checkpoint (defaults for a fresh run)."""

    iteration: int = 0
    optimizer_step: int = 0
    trained_tokens: int = 0
    grad_accum: Any = None
    # Valid tokens behind ``grad_accum`` on this rank, for losses normalized
    # over the whole accumulated step (GRPO ``dapo``). ``None`` when not saved.
    grad_accum_tokens: Optional[float] = None

    @property
    def start_iteration(self) -> int:
        return self.iteration + 1


def checkpoint_dir(adapter_file, iteration: int) -> Path:
    return Path(adapter_file).parent / f"{iteration:07d}_training_checkpoint"


def _write_safetensors_atomic(path: Path, arrays: dict) -> None:
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    mx.save_safetensors(str(temporary), arrays)
    os.replace(temporary, path)


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _mlx_rng_key() -> mx.array:
    return mx.random.state[0]


def _set_mlx_rng_key(key: mx.array) -> None:
    # The global MLX key is two uint32 words; seeding with their 64-bit value
    # reproduces it exactly and works whether or not the state is assignable.
    high, low = (int(word) for word in key.tolist())
    mx.random.seed((high << 32) | low)


def _numpy_state_to_json() -> dict:
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "algorithm": algorithm,
        "keys": keys.tolist(),
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _numpy_state_from_json(state: dict) -> None:
    np.random.set_state(
        (
            state["algorithm"],
            np.asarray(state["keys"], dtype=np.uint32),
            state["position"],
            state["has_gauss"],
            state["cached_gaussian"],
        )
    )


def _rank_file(path: Path, rank: int, suffix: str) -> Path:
    return path / f"rank_{rank:05d}{suffix}"


def _barrier(group) -> None:
    if group.size() > 1:
        mx.eval(mx.distributed.all_sum(mx.array(0), group=group))


def save_training_state(
    path,
    *,
    model,
    optimizer,
    iteration: int,
    optimizer_step: int = 0,
    grad_accum=None,
    trained_tokens: int = 0,
    group=None,
    grad_accum_tokens=None,
) -> Path:
    """Write the full training state to ``path`` (a directory).

    Must be called on every rank. Rank 0 writes the replicated state (weights,
    optimizer, counters); every rank writes its own RNG state and pending
    local gradients, which differ between data-parallel workers.
    """
    group = group or mx.distributed.init()
    rank, world_size = group.rank(), group.size()
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        # Invalidate an older checkpoint before replacing any of its files.
        (path / STATE_FILE).unlink(missing_ok=True)
    _barrier(group)
    mx.eval(model.trainable_parameters(), optimizer.state, mx.random.state, grad_accum)

    if rank == 0:
        _write_safetensors_atomic(
            path / "model.safetensors",
            dict(tree_flatten(model.trainable_parameters())),
        )
        _write_safetensors_atomic(
            path / "optimizer.safetensors", dict(tree_flatten(optimizer.state))
        )

    rank_arrays = {"rng_key": _mlx_rng_key()}
    if grad_accum is not None:
        rank_arrays.update(
            {f"grad.{name}": value for name, value in tree_flatten(grad_accum)}
        )
    if grad_accum_tokens is not None:
        rank_arrays["grad_accum_tokens"] = mx.array(grad_accum_tokens, mx.float32)
    _write_safetensors_atomic(_rank_file(path, rank, ".safetensors"), rank_arrays)
    _write_json_atomic(
        _rank_file(path, rank, ".json"),
        {
            "has_grad_accum": grad_accum is not None,
            "has_grad_accum_tokens": grad_accum_tokens is not None,
            "numpy_random_state": _numpy_state_to_json(),
        },
    )

    # state.json is the commit marker: only write it once every rank is done.
    _barrier(group)
    if rank == 0:
        _write_json_atomic(
            path / STATE_FILE,
            {
                "version": CHECKPOINT_VERSION,
                "world_size": world_size,
                "iteration": int(iteration),
                "optimizer_step": int(optimizer_step),
                "trained_tokens": int(trained_tokens),
            },
        )
    _barrier(group)
    return path


def load_training_state(path, *, model, optimizer, group=None) -> TrainingProgress:
    """Restore a directory written by :func:`save_training_state` on every rank."""
    group = group or mx.distributed.init()
    rank = group.rank()
    path = Path(path)
    state_file = path / STATE_FILE
    if not state_file.exists():
        raise FileNotFoundError(
            f"{path} is not a complete training checkpoint (missing {STATE_FILE})."
        )
    metadata = json.loads(state_file.read_text(encoding="utf-8"))
    if metadata.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint version {metadata.get('version')!r}; "
            f"expected {CHECKPOINT_VERSION}."
        )
    if metadata["world_size"] != group.size():
        raise ValueError(
            f"Checkpoint was written by {metadata['world_size']} worker(s) but "
            f"this run has {group.size()}; resume with the same world size."
        )

    model.load_weights(str(path / "model.safetensors"), strict=False)
    # The setter marks the optimizer uninitialised; ``init`` later only fills
    # in entries that are missing, so the restored moments are kept.
    optimizer.state = tree_unflatten(
        list(mx.load(str(path / "optimizer.safetensors")).items())
    )

    rank_arrays = mx.load(str(_rank_file(path, rank, ".safetensors")))
    rank_meta = json.loads(_rank_file(path, rank, ".json").read_text(encoding="utf-8"))
    _set_mlx_rng_key(rank_arrays["rng_key"])
    _numpy_state_from_json(rank_meta["numpy_random_state"])

    grad_accum = None
    if rank_meta["has_grad_accum"]:
        # Rebuild on the parameter tree so empty sub-trees (dropped when
        # flattening) line up with freshly computed gradients.
        grad_accum = tree_map_with_path(
            lambda name, _: rank_arrays[f"grad.{name}"], model.trainable_parameters()
        )
    mx.eval(model.trainable_parameters(), optimizer.state, mx.random.state, grad_accum)
    grad_accum_tokens = None
    if rank_meta.get("has_grad_accum_tokens"):
        grad_accum_tokens = rank_arrays["grad_accum_tokens"].item()
    return TrainingProgress(
        iteration=metadata["iteration"],
        optimizer_step=metadata["optimizer_step"],
        trained_tokens=metadata["trained_tokens"],
        grad_accum=grad_accum,
        grad_accum_tokens=grad_accum_tokens,
    )


def resume_training(args, model, optimizer) -> TrainingProgress:
    """Restore ``args.resume_checkpoint`` if set; call before compiling steps."""
    path = getattr(args, "resume_checkpoint", None)
    if path is None:
        return TrainingProgress()
    progress = load_training_state(path, model=model, optimizer=optimizer)
    tqdm.write(f"Resumed training state from {path} at iteration {progress.iteration}.")
    if progress.start_iteration > args.iters:
        tqdm.write(
            f"Checkpoint already reached iteration {progress.iteration}; "
            f"increase --iters (currently {args.iters}) to keep training."
        )
    return progress


def save_checkpoint(
    args,
    iteration: int,
    *,
    model,
    optimizer,
    optimizer_step: int = 0,
    grad_accum=None,
    trained_tokens: int = 0,
    final: bool = False,
    grad_accum_tokens=None,
) -> None:
    """Save trained weights and the resumable state.

    Call on every rank: weight files are written by rank 0, per-rank state by
    each worker. Writes ``args.adapter_file`` plus, for periodic saves, a
    numbered weight snapshot and ``NNNNNNN_training_checkpoint/``; for the
    final save, ``final_training_checkpoint/``.
    """
    rank = mx.distributed.init().rank()
    adapter_file = Path(args.adapter_file)
    if final:
        state_dir = adapter_file.parent / FINAL_CHECKPOINT_NAME
        written = [str(adapter_file)]
    else:
        snapshot = adapter_file.parent / f"{iteration:07d}_adapters.safetensors"
        state_dir = checkpoint_dir(adapter_file, iteration)
        written = [str(adapter_file), str(snapshot)]

    if rank == 0:
        weights = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(adapter_file), weights)
        if not final:
            mx.save_safetensors(str(snapshot), weights)

    if getattr(args, "save_training_state", True):
        save_training_state(
            state_dir,
            model=model,
            optimizer=optimizer,
            iteration=iteration,
            optimizer_step=optimizer_step,
            grad_accum=grad_accum,
            trained_tokens=trained_tokens,
            grad_accum_tokens=grad_accum_tokens,
        )
        written.append(str(state_dir))

    if rank == 0:
        label = "final weights" if final else f"Iter {iteration}: weights"
        tqdm.write(f"\nSaved {label} to {', '.join(written)}.")
