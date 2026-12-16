"""Locate mlx-lm modules across releases.

Releases up to 0.32 keep the shared recurrence helpers in
``mlx_lm.models.gated_delta`` and ``mlx_lm.models.ssm`` and every model in a
single ``mlx_lm/models/<name>.py`` file.  Newer mlx-lm moves the helpers to
``mlx_lm.layers.recurrent`` and splits models into packages whose layers live
in ``mlx_lm/models/<name>/layers.py``.  The patches in this package resolve
the module through here so one code path supports both layouts.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Optional


def _first_importable(*names: str) -> Optional[ModuleType]:
    for name in names:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            # Only skip a candidate that is itself absent; a missing
            # dependency inside an existing module is a real error.
            missing = error.name or ""
            if name != missing and not name.startswith(missing + "."):
                raise
    return None


def gated_delta_module() -> ModuleType:
    """Module defining ``gated_delta_update`` and ``gated_delta_ops``."""
    module = _first_importable("mlx_lm.layers.recurrent", "mlx_lm.models.gated_delta")
    if module is None:
        raise ImportError(
            "Could not find mlx-lm's gated-delta implementation "
            "(mlx_lm.layers.recurrent or mlx_lm.models.gated_delta)."
        )
    return module


def ssm_module() -> ModuleType:
    """Module defining ``ssm_update`` and ``ssm_attn``."""
    module = _first_importable("mlx_lm.layers.recurrent", "mlx_lm.models.ssm")
    if module is None:
        raise ImportError(
            "Could not find mlx-lm's SSM implementation "
            "(mlx_lm.layers.recurrent or mlx_lm.models.ssm)."
        )
    return module


def model_module(name: str) -> Optional[ModuleType]:
    """Module holding the layer classes and helpers of model ``name``."""
    return _first_importable(f"mlx_lm.models.{name}.layers", f"mlx_lm.models.{name}")
