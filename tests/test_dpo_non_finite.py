"""A non-finite DPO loss must stop training, not continue on NaN weights."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx_lm.models import llama

from mlx_lm_lora.trainer import dpo_trainer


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


class DPONonFiniteLossTest(unittest.TestCase):
    def _train(self, loss_fn, directory):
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
            _tiny_model(), ref, optim.SGD(learning_rate=0.1), _rows(), args=args,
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

    def test_finite_loss_trains_and_saves(self):
        with tempfile.TemporaryDirectory() as directory:
            self._train(dpo_trainer.dpo_loss, directory)
            self.assertTrue((Path(directory) / "adapters.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
