import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

from mlx_lm_lora.recurrent_patch import model_uses_recurrence

WORKER = Path(__file__).with_name("recurrent_worker.py")
HAS_FAST_OP = callable(getattr(mx.fast, "gated_delta_update", None))
HAS_QWEN4_EXP = importlib.util.find_spec("mlx_lm.models.qwen4_exp") is not None
HAS_QWEN3_5 = importlib.util.find_spec("mlx_lm.models.qwen3_5") is not None

# Gradients of the fast op and the per-token ops path differ only by float32
# accumulation order.
LOSS_TOL = 1e-4
GRAD_TOL = 1e-3


def run_worker(arch, mode):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(WORKER.parent.parent), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, str(WORKER), arch, mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise AssertionError(f"worker failed:\n{result.stderr[-2000:]}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def fake_model(*classes):
    """Model whose ``named_modules`` yields instances of the given classes."""
    modules = [("", object())] + [(f"m{i}", cls()) for i, cls in enumerate(classes)]
    return SimpleNamespace(named_modules=lambda: modules)


def class_in(module_path, name="Block"):
    return type(name, (), {"__module__": module_path})


class ModelUsesRecurrenceTest(unittest.TestCase):
    def test_flat_module_layout(self):
        # mlx-lm <= 0.32: one file per model.
        self.assertTrue(
            model_uses_recurrence(fake_model(class_in("mlx_lm.models.qwen3_5")))
        )

    def test_package_module_layout(self):
        # Newer mlx-lm: layers live in ``mlx_lm.models.<name>.layers``.
        for name in ("qwen3_5", "qwen3_next", "qwen4_exp", "mamba", "jamba"):
            with self.subTest(name=name):
                cls = class_in(f"mlx_lm.models.{name}.layers")
                self.assertTrue(model_uses_recurrence(fake_model(cls)))

    def test_gated_delta_net_class_name(self):
        cls = class_in("mlx_lm.models.some_new_model.layers", "GatedDeltaNet")
        self.assertTrue(model_uses_recurrence(fake_model(cls)))
        # Only mlx-lm's own layers are rebound by the patch.
        cls = class_in("some_package.layers", "GatedDeltaNet")
        self.assertFalse(model_uses_recurrence(fake_model(cls)))

    def test_attention_only_model(self):
        cls = class_in("mlx_lm.models.llama.layers", "Attention")
        self.assertFalse(model_uses_recurrence(fake_model(cls)))

    def test_model_without_named_modules(self):
        self.assertFalse(model_uses_recurrence(object()))


class ModuleResolutionTest(unittest.TestCase):
    def test_gated_delta_module_has_the_functions_the_patch_wraps(self):
        from mlx_lm_lora.mlx_lm_compat import gated_delta_module, ssm_module

        gated_delta = gated_delta_module()
        for name in (
            "gated_delta_update",
            "gated_delta_ops",
            "_gated_delta_step_ops",
            "compute_g",
        ):
            self.assertTrue(hasattr(gated_delta, name), name)
        self.assertTrue(hasattr(ssm_module(), "ssm_attn"))

    def test_missing_model_module(self):
        from mlx_lm_lora.mlx_lm_compat import model_module

        self.assertIsNone(model_module("definitely_not_a_model"))


@unittest.skipUnless(HAS_FAST_OP and HAS_QWEN3_5, "needs mx.fast.gated_delta_update")
class Qwen35RoutingTest(unittest.TestCase):
    def check_routed(self, result):
        self.assertTrue(result["uses_recurrence"])
        self.assertTrue(result["installed"])
        # Unpatched: per-token loop only (3 gated-delta layers x 32 tokens).
        self.assertEqual(result["baseline_calls"]["fast_op"], 0)
        self.assertGreater(result["baseline_calls"]["ops_steps"], 0)
        # Patched: the fast op replaces the per-token loop.
        self.assertGreater(result["patched_calls"]["fast_op"], 0)
        self.assertEqual(result["patched_calls"]["ops_steps"], 0)
        self.assertLess(result["loss_rel_diff"], LOSS_TOL)
        self.assertLess(result["grad_max_rel_diff"], GRAD_TOL)

    def test_enable_fast_vjps_routes_and_matches_ops(self):
        self.check_routed(run_worker("qwen3_5", "fast"))

    def test_enable_memory_safe_recurrences_routes_and_matches_ops(self):
        self.check_routed(run_worker("qwen3_5", "safe"))


@unittest.skipUnless(HAS_QWEN3_5, "needs mlx_lm.models.qwen3_5")
class Qwen35FallbackTest(unittest.TestCase):
    def test_checkpointed_fallback_without_fast_op(self):
        result = run_worker("qwen3_5", "safe_nofast")
        self.assertTrue(result["checkpointed_ops"])
        self.assertEqual(result["patched_calls"]["fast_op"], 0)
        self.assertGreater(result["patched_calls"]["ops_steps"], 0)
        self.assertLess(result["loss_rel_diff"], LOSS_TOL)
        self.assertLess(result["grad_max_rel_diff"], GRAD_TOL)

    def test_masked_calls_use_existing_implementation(self):
        result = run_worker("qwen3_5", "op_mask")
        self.assertEqual(result["calls"]["fast_op"], 0)
        self.assertGreater(result["calls"]["ops_steps"], 0)
        self.assertLess(result["max_rel_diff"], 1e-6)


@unittest.skipUnless(HAS_FAST_OP and HAS_QWEN4_EXP, "needs qwen4_exp and the fast op")
class Qwen4ExpRoutingTest(unittest.TestCase):
    def test_enable_fast_vjps_routes_and_matches_ops(self):
        result = run_worker("qwen4_exp", "fast")
        self.assertTrue(result["uses_recurrence"])
        self.assertTrue(result["installed"])
        self.assertGreater(result["baseline_calls"]["ops_steps"], 0)
        self.assertGreater(result["patched_calls"]["fast_op"], 0)
        self.assertEqual(result["patched_calls"]["ops_steps"], 0)
        self.assertLess(result["loss_rel_diff"], LOSS_TOL)
        self.assertLess(result["grad_max_rel_diff"], GRAD_TOL)


if __name__ == "__main__":
    unittest.main()
