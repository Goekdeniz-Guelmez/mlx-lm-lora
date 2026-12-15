"""dpo_norm: sigmoid DPO on mean per-token log-probs (open-instruct's default)."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models import llama

from mlx_lm_lora import train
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


class DPONormTest(unittest.TestCase):
    def test_scores_are_means_over_response_tokens(self):
        scores = mx.array([[2.0, 4.0, 0.0]])
        mask = mx.array([[1.0, 1.0, 1.0, 0.0]])  # 2 scored targets after the shift
        self.assertEqual(
            dpo_trainer.compute_score(scores, mask, "dpo_norm").item(), 3.0
        )

    def test_matches_open_instruct_dpo_norm(self):
        """open-instruct dpo_utils: average log-probs, then -logsigmoid(beta * margin)."""
        policy_chosen = np.array([[-1.0, -2.0, 0.0], [-0.5, -0.5, -0.5]])
        policy_rejected = np.array([[-3.0, 0.0, 0.0], [-1.0, -2.0, -4.0]])
        ref_chosen = np.array([[-1.5, -1.5, 0.0], [-1.0, -0.5, -0.5]])
        ref_rejected = np.array([[-2.0, 0.0, 0.0], [-1.0, -1.0, -3.0]])
        chosen_mask = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.float32)
        rejected_mask = np.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=np.float32)
        beta = 0.5

        def mean(scores, mask):
            m = mask[:, 1:]
            return (scores * m).sum(-1) / m.sum(-1)

        margin = (
            mean(policy_chosen, chosen_mask) - mean(policy_rejected, rejected_mask)
        ) - (mean(ref_chosen, chosen_mask) - mean(ref_rejected, rejected_mask))
        expected = np.mean(np.log1p(np.exp(-beta * margin)))

        cm, rm = mx.array(chosen_mask), mx.array(rejected_mask)
        score = lambda s, m: dpo_trainer.compute_score(mx.array(s), m, "dpo_norm")
        loss, _, _, _ = dpo_trainer.dpo_loss(
            policy_chosen_score=score(policy_chosen, cm),
            policy_rejected_score=score(policy_rejected, rm),
            reference_chosen_score=score(ref_chosen, cm),
            reference_rejected_score=score(ref_rejected, rm),
            chosen_masks=cm,
            rejected_masks=rm,
            beta=beta,
            delta=0.0,
            loss_type="dpo_norm",
        )
        self.assertAlmostEqual(loss.item(), float(expected), places=6)

    def test_logged_logps_are_mean_token_logps(self):
        """Mean-score losses must not be divided by the token count again."""
        policy_chosen = mx.array([[-1.0, -2.0, 0.0], [-0.5, -0.5, -0.5]])
        policy_rejected = mx.array([[-3.0, 0.0, 0.0], [-1.0, -2.0, -4.0]])
        chosen_mask = mx.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=mx.float32)
        rejected_mask = mx.array([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=mx.float32)
        # Per-row mean token log-probs: chosen (-1.5, -0.5), rejected (-3, -7/3).
        expected_chosen = (-1.5 + -0.5) / 2
        expected_rejected = (-3.0 + -7.0 / 3) / 2

        for loss_type in ("sigmoid", "dpo_norm", "ipo"):
            with self.subTest(loss_type=loss_type):
                chosen = dpo_trainer.compute_score(
                    policy_chosen, chosen_mask, loss_type
                )
                rejected = dpo_trainer.compute_score(
                    policy_rejected, rejected_mask, loss_type
                )
                _, _, _, metrics = dpo_trainer.dpo_loss(
                    policy_chosen_score=chosen,
                    policy_rejected_score=rejected,
                    reference_chosen_score=mx.zeros_like(chosen),
                    reference_rejected_score=mx.zeros_like(rejected),
                    chosen_masks=chosen_mask,
                    rejected_masks=rejected_mask,
                    beta=0.1,
                    delta=0.0,
                    loss_type=loss_type,
                )
                self.assertAlmostEqual(
                    metrics["policy_chosen_logps"].item(), expected_chosen, places=6
                )
                self.assertAlmostEqual(
                    metrics["policy_rejected_logps"].item(),
                    expected_rejected,
                    places=6,
                )

    def _train_once(self):
        rows = [
            {
                "chosen": [1, 2, i + 3, i + 4, 5, 6],
                "rejected": [1, 2, i + 5, 7, i + 8],
                "chosen_prompt_length": 2,
                "rejected_prompt_length": 2,
                "prompt_length": 2,
            }
            for i in range(4)
        ]
        model, ref = _tiny_model(), _tiny_model().freeze()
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
                    save_training_state=False,
                    adapter_file=str(Path(directory) / "adapters.safetensors"),
                ),
                loss_type="dpo_norm",
            )
        return dict(tree_flatten(model.trainable_parameters()))

    def test_training_with_dpo_norm_updates_finite_weights(self):
        before = dict(tree_flatten(_tiny_model().trainable_parameters()))
        after = self._train_once()
        changed = any(
            not np.allclose(np.array(after[name]), np.array(value))
            for name, value in before.items()
        )
        self.assertTrue(changed)
        self.assertTrue(all(np.isfinite(np.array(v)).all() for v in after.values()))

    def test_cli_accepts_dpo_norm_for_dpo_and_refuses_it_elsewhere(self):
        parsed = train.build_parser().parse_args(["--dpo-cpo-loss-type", "dpo_norm"])
        self.assertEqual(parsed.dpo_cpo_loss_type, "dpo_norm")
        with self.assertRaisesRegex(
            ValueError, "only implemented for --train-mode dpo"
        ):
            train.main({"train_mode": "cpo", "dpo_cpo_loss_type": "dpo_norm"})


if __name__ == "__main__":
    unittest.main()
