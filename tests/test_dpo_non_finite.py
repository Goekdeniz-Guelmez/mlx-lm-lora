"""A non-finite DPO loss or gradient must stop training on every rank.

Training must stop before the optimizer update applies it and before any
checkpoint is written, not continue (or save) NaN weights.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models import llama

from mlx_lm_lora.trainer import dpo_trainer

REPO = Path(__file__).resolve().parents[1]


def _tiny_model():
    mx.random.seed(0)
    return llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=32,
        )
    )


def _rows():
    return [
        {
            "chosen": [1, 2, i + 3, i + 4, 5, 6],
            "rejected": [1, 2, i + 5, 7, i + 8, 9],
            "chosen_prompt_length": 2,
            "rejected_prompt_length": 2,
            "prompt_length": 2,
        }
        for i in range(8)
    ]


@mx.custom_function
def _nan_gradient(x):
    return x


@_nan_gradient.vjp
def _nan_gradient_vjp(primals, cotangent, output):
    return mx.full(cotangent.shape, float("nan"), dtype=cotangent.dtype)


def _weights(model):
    return {k: np.array(v) for k, v in tree_flatten(model.parameters())}


class DPONonFiniteLossTest(unittest.TestCase):
    def _train(self, loss_fn, directory, model=None):
        np.random.seed(0)
        args = dpo_trainer.DPOTrainingArgs(
            batch_size=4,
            iters=3,
            steps_per_report=1,
            steps_per_eval=1000,
            steps_per_save=1000,
            max_seq_length=64,
            adapter_file=str(Path(directory) / "adapters.safetensors"),
        )
        ref = _tiny_model().freeze()
        dpo_trainer.train_dpo(
            model if model is not None else _tiny_model(),
            ref,
            optim.SGD(learning_rate=0.1),
            _rows(),
            args=args,
            loss_fn=loss_fn,
        )

    def test_non_finite_loss_aborts_before_saving(self):
        def nan_loss(**kwargs):
            loss, reward, tokens, metrics = dpo_trainer.dpo_loss(**kwargs)
            return loss * mx.array(float("nan")), reward, tokens, metrics

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FloatingPointError, "iteration 1"):
                self._train(nan_loss, directory)
            self.assertFalse((Path(directory) / "adapters.safetensors").exists())

    def test_non_finite_gradient_aborts_before_the_update(self):
        """A finite loss with NaN gradients must not reach the weights."""

        def nan_gradient_loss(**kwargs):
            kwargs["policy_chosen_score"] = _nan_gradient(kwargs["policy_chosen_score"])
            return dpo_trainer.dpo_loss(**kwargs)

        model = _tiny_model()
        before = _weights(model)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FloatingPointError, "iteration 1"):
                self._train(nan_gradient_loss, directory, model=model)
            self.assertFalse((Path(directory) / "adapters.safetensors").exists())
        after = _weights(model)
        for key, value in before.items():
            np.testing.assert_array_equal(after[key], value, err_msg=key)

    def test_non_finite_flag_is_reduced_across_ranks(self):
        """A finite local step still aborts when another rank reports NaN."""
        reduced = []
        all_sum = mx.distributed.all_sum

        def other_rank_is_non_finite(x, *args, **kwargs):
            # Stand-in for a second rank that contributes one non-finite flag.
            reduced.append(x)
            return all_sum(x, *args, **kwargs) + 1

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(mx.distributed, "all_sum", other_rank_is_non_finite):
                with self.assertRaisesRegex(
                    FloatingPointError, "iteration 1 on 1 rank"
                ):
                    self._train(dpo_trainer.dpo_loss, directory)
            self.assertFalse((Path(directory) / "adapters.safetensors").exists())
        # This rank's own flag was finite (0) and was the value reduced.
        self.assertEqual(reduced[0].item(), 0.0)

    def test_finite_loss_trains_and_saves(self):
        with tempfile.TemporaryDirectory() as directory:
            self._train(dpo_trainer.dpo_loss, directory)
            self.assertTrue((Path(directory) / "adapters.safetensors").exists())


WORKER = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np

    sys.path.insert(0, sys.argv[2])
    from test_dpo_non_finite import _rows, _tiny_model

    from mlx_lm_lora.trainer import distributed, dpo_trainer

    group = distributed.init_distributed("ring")
    rank = group.rank()
    out = Path(sys.argv[1])

    def nan_on_rank_1(**kwargs):
        loss, reward, tokens, metrics = dpo_trainer.dpo_loss(**kwargs)
        if rank == 1:
            loss = loss * mx.array(float("nan"))
        return loss, reward, tokens, metrics

    np.random.seed(0)
    args = dpo_trainer.DPOTrainingArgs(
        batch_size=4,
        iters=3,
        steps_per_report=1000,
        steps_per_eval=1000,
        steps_per_save=1,
        max_seq_length=64,
        adapter_file=str(out / "adapters.safetensors"),
    )
    try:
        dpo_trainer.train_dpo(
            _tiny_model(),
            _tiny_model().freeze(),
            optim.SGD(learning_rate=0.1),
            _rows(),
            args=args,
            loss_fn=nan_on_rank_1,
        )
    except FloatingPointError as error:
        print("aborted", rank, error, flush=True)
    else:
        print("finished", rank, flush=True)
    """
)


@unittest.skipUnless(shutil.which("mlx.launch"), "mlx.launch is not installed")
class DPONonFiniteRingTest(unittest.TestCase):
    def test_nan_on_one_rank_aborts_every_rank_before_saving(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "worker.py"
            script.write_text(WORKER)
            env = dict(os.environ, PYTHONPATH=str(REPO))
            result = subprocess.run(
                ["mlx.launch", "-n", "2", "--backend", "ring", "--"]
                + [sys.executable, str(script), tmp, str(REPO / "tests")],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
            )
            saved = (Path(tmp) / "adapters.safetensors").exists()
        output = result.stdout + result.stderr[-2000:]
        # mlx.launch exits 0 even when a rank fails, so check both ranks.
        self.assertIn("aborted 0", result.stdout, output)
        self.assertIn("aborted 1", result.stdout, output)
        self.assertFalse(saved, "rank 0 saved weights after a non-finite step")


if __name__ == "__main__":
    unittest.main()
