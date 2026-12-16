"""Sequence-split (--seq-step-size) DPO must compute gradients and train."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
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


class DPOSeqSplitTest(unittest.TestCase):
    def test_seq_split_step_updates_finite_weights(self):
        rows = [
            {
                "chosen": [1, 2, i + 3, i + 4, 5, 6, 7, 8, 9, 10],
                "rejected": [1, 2, i + 5, 7, i + 8, 11, 12, 13, 14],
                "chosen_prompt_length": 2,
                "rejected_prompt_length": 2,
                "prompt_length": 2,
            }
            for i in range(4)
        ]
        model, ref = _tiny_model(), _tiny_model().freeze()
        before = {k: np.array(v) for k, v in tree_flatten(model.trainable_parameters())}
        np.random.seed(0)
        with tempfile.TemporaryDirectory() as directory:
            dpo_trainer.train_dpo(
                model,
                ref,
                optim.SGD(learning_rate=0.5),
                rows,
                args=dpo_trainer.DPOTrainingArgs(
                    batch_size=4,
                    iters=1,
                    steps_per_report=1,
                    steps_per_eval=1000,
                    steps_per_save=1000,
                    max_seq_length=64,
                    seq_step_size=4,
                    save_training_state=False,
                    adapter_file=str(Path(directory) / "adapters.safetensors"),
                ),
            )
        after = {k: np.array(v) for k, v in tree_flatten(model.trainable_parameters())}
        self.assertTrue(any(not np.allclose(after[k], v) for k, v in before.items()))
        self.assertTrue(all(np.isfinite(v).all() for v in after.values()))


if __name__ == "__main__":
    unittest.main()
