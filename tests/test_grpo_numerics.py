"""Numerical and rollout regressions for the GRPO trainer."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from mlx_lm_lora.trainer import grpo_trainer as grpo


class TableModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mx.array([[0.0, 1.0, -1.0], [1.0, 0.0, -1.0], [0.0, -1.0, 1.0]])

    def __call__(self, inputs):
        return self.weight[inputs]


def objective(logps, refs, mask, advantages=None, **kwargs):
    options = dict(
        beta=0.1,
        epsilon=0.2,
        epsilon_high=0.2,
        max_tokens=4,
        importance_sampling_level="token",
        grpo_loss_type="grpo",
    )
    options.update(kwargs)
    return grpo._grpo_objective(
        logps,
        refs,
        mask,
        mx.ones((logps.shape[0],)) if advantages is None else advantages,
        **options,
    )


class GRPONumericsTest(unittest.TestCase):
    def test_kl_matches_estimator_and_reference_has_no_gradient(self):
        policy = mx.array([[-2.0, -3.0]])
        reference = mx.array([[-1.0, -4.0]])
        mask = mx.ones((1, 2), dtype=mx.bool_)
        loss, _, metrics = objective(policy, reference, mask)
        expected = np.mean(np.expm1([1.0, -1.0]) - [1.0, -1.0])
        self.assertAlmostEqual(metrics["kl"].item(), expected, delta=3e-6)
        self.assertAlmostEqual(loss.item(), -1 + 0.1 * expected, places=6)
        ref_grad = mx.grad(lambda ref: objective(policy, ref, mask)[0])(reference)
        self.assertTrue(mx.array_equal(ref_grad, mx.zeros_like(reference)).item())
        policy_grad = mx.grad(lambda p: objective(p, reference, mask)[0])(policy)
        expected_grad = (-1 + 0.1 * (1 - np.exp([1.0, -1.0]))) / 2
        np.testing.assert_allclose(np.array(policy_grad)[0], expected_grad, rtol=1e-5)

    def test_extreme_ratios_have_finite_loss_and_gradient(self):
        policy = mx.array([[-1000.0, -1.0]])
        reference = mx.array([[-1.0, -1000.0]])
        mask = mx.ones((1, 2), dtype=mx.bool_)
        loss, _, metrics = objective(policy, reference, mask)
        grad = mx.grad(lambda p: objective(p, reference, mask)[0])(policy)
        self.assertTrue(mx.isfinite(loss).item())
        self.assertTrue(mx.all(mx.isfinite(grad)).item())
        self.assertEqual(metrics["kl_clip_ratio"].item(), 0.5)

    def test_near_identical_policies_have_nonnegative_small_kl(self):
        policy = mx.array([[-1.0, -1.0]])
        refs = policy + mx.array([[1e-4, -1e-4]])
        _, _, metrics = objective(policy, refs, mx.ones((1, 2), dtype=mx.bool_))
        self.assertGreaterEqual(metrics["kl"].item(), 0)
        self.assertAlmostEqual(metrics["kl"].item(), 5e-9, delta=1e-11)

    def test_masked_nan_and_empty_rows_do_not_poison_loss(self):
        logps = mx.array([[-1.0, float("nan")], [float("nan"), float("nan")]])
        refs = mx.array([[-2.0, float("inf")], [float("nan"), float("inf")]])
        mask = mx.array([[True, False], [False, False]])
        for variant in ("grpo", "bnpo", "dr_grpo"):
            with self.subTest(variant=variant):
                loss, tokens, metrics = objective(
                    logps, refs, mask, grpo_loss_type=variant
                )
                grad = mx.grad(
                    lambda p: objective(p, refs, mask, grpo_loss_type=variant)[0]
                )(logps)
                self.assertTrue(mx.isfinite(loss).item())
                self.assertEqual(tokens.item(), 1)
                self.assertTrue(all(mx.isfinite(v).item() for v in metrics.values()))
                self.assertTrue(mx.all(mx.isfinite(grad)).item())
                self.assertEqual(grad[0, 1].item(), 0)
                self.assertTrue(mx.all(grad[1] == 0).item())

    def test_loss_normalizations(self):
        logps = mx.zeros((2, 3))
        mask = mx.array([[True, False, False], [True, True, True]])
        for variant, expected in (("grpo", -2.0), ("bnpo", -2.5), ("dr_grpo", -1.25)):
            loss, _, _ = objective(
                logps, logps, mask, mx.array([1.0, 3.0]), beta=0, grpo_loss_type=variant
            )
            self.assertEqual(loss.item(), expected)

    def test_on_policy_gradient_survives_for_both_importance_levels(self):
        logps = mx.zeros((1, 3))
        mask = mx.array([[True, True, False]])
        for level in ("token", "sequence"):
            grad = mx.grad(
                lambda p: objective(
                    p, logps, mask, beta=0, importance_sampling_level=level
                )[0]
            )(logps)
            self.assertTrue(mx.allclose(grad, mx.array([[-0.5, -0.5, 0]])).item())

    def test_large_logits_are_not_downcast_to_float16(self):
        logits = mx.array([[[100000.0, 100001.0, 99999.0]]])
        selected = grpo._select_token_logps(logits, mx.array([[1]]), mx.array([[True]]))
        self.assertAlmostEqual(
            selected.item(), -np.log1p(np.exp(-1) + np.exp(-2)), places=6
        )
        grad = mx.grad(
            lambda x: grpo._select_token_logps(
                x, mx.array([[1]]), mx.array([[True]])
            ).sum()
        )(logits)
        self.assertTrue(mx.all(mx.isfinite(grad)).item())

    def test_float16_and_bfloat16_scoring_produce_float32(self):
        for dtype in (mx.float16, mx.bfloat16):
            logits = mx.array([[[0.0, -100.0, 1.0]]], dtype=dtype)
            result = grpo._select_token_logps(
                logits, mx.array([[1]]), mx.array([[True]])
            )
            self.assertEqual(result.dtype, mx.float32)
            self.assertAlmostEqual(result.item(), -101.31326, places=4)

    def test_masked_nonfinite_logits_have_zero_scores_and_gradients(self):
        logits = mx.array([[[1.0, 2.0, 3.0], [float("nan"), float("inf"), 0.0]]])
        targets = mx.array([[1, 0]])
        mask = mx.array([[True, False]])
        scores = grpo._select_token_logps(logits, targets, mask)
        grad = mx.grad(lambda x: grpo._select_token_logps(x, targets, mask).sum())(
            logits
        )
        self.assertTrue(mx.all(mx.isfinite(scores)).item())
        self.assertTrue(mx.all(mx.isfinite(grad)).item())
        self.assertEqual(scores[0, 1].item(), 0)
        self.assertTrue(mx.all(grad[0, 1] == 0).item())

    def test_prompt_cropping_preserves_dense_loss_and_gradients(self):
        model, reference = TableModel(), TableModel()
        reference.weight = reference.weight * 0.5
        batch = ([[0, 1, 2, 1], [1, 2]], None, None, None, None)
        completions = [mx.array([0, 2]), mx.array([1]), mx.array([], dtype=mx.int32)]
        indices = [0, 1, 1]
        advantages = mx.array([1.0, -1.0, 2.0])
        inputs, mask, _ = grpo._prepare_grpo_inputs(batch, completions, indices)
        refs = grpo._get_token_logps(reference, inputs, mask)

        def dense_loss(m):
            return objective(
                grpo._get_token_logps(m, inputs, mask), refs, mask, advantages
            )[0]

        expected, expected_grad = nn.value_and_grad(model, dense_loss)(model)
        (actual, _, _), actual_grad = nn.value_and_grad(model, grpo.grpo_loss)(
            model,
            reference,
            batch,
            completions,
            batch_indices=indices,
            advantages=advantages,
            epsilon=0.2,
            max_tokens=4,
        )
        self.assertAlmostEqual(actual.item(), expected.item(), places=6)
        self.assertTrue(
            mx.allclose(
                actual_grad["weight"], expected_grad["weight"], atol=1e-6
            ).item()
        )

    def test_prompt_conditioning_includes_first_completion_token(self):
        model = TableModel()
        batch = ([[0, 1], [2]], None, None, None, None)
        completions = [mx.array([0]), mx.array([1, 0]), mx.array([], dtype=mx.int32)]
        inputs, mask, lengths = grpo._prepare_grpo_inputs(batch, completions, [0, 1, 1])
        self.assertEqual(inputs.tolist(), [[0, 1, 0], [2, 1, 0], [2, 0, 0]])
        self.assertEqual(mask.tolist(), [[False, True], [True, True], [False, False]])
        self.assertEqual(lengths.tolist(), [1, 2, 0])
        logps = grpo._get_token_logps(model, inputs, mask)
        expected = nn.log_softmax(model.weight[1])[0]
        self.assertAlmostEqual(logps[0, 1].item(), expected.item(), places=6)

    def test_empty_completions_have_zero_loss_and_gradient(self):
        model = TableModel()

        for prompt in ([1], [0, 1, 2]):
            with self.subTest(prompt=prompt):

                def loss_fn(m):
                    return grpo.grpo_loss(
                        m,
                        None,
                        ([prompt], None, None, None, None),
                        [mx.array([], dtype=mx.int32)],
                        batch_indices=[0],
                        advantages=mx.array([1.0]),
                    )

                (loss, tokens, metrics), grads = nn.value_and_grad(model, loss_fn)(
                    model
                )
                self.assertEqual(loss.item(), 0)
                self.assertEqual(tokens.item(), 0)
                self.assertTrue(mx.all(grads["weight"] == 0).item())
                self.assertTrue(all(mx.isfinite(v).item() for v in metrics.values()))

    def test_microbatches_preserve_full_loss_gradients_and_metrics(self):
        model = TableModel()
        reference = TableModel()
        reference.weight = reference.weight * 0.5
        completions = [mx.array([0, 1, 0]), mx.array([], dtype=mx.int32), mx.array([1])]
        for variant in ("grpo", "bnpo", "dr_grpo"):
            for level in ("token", "sequence"):
                kwargs = dict(
                    ref_model=reference,
                    batch=([[1], [2]], None, None, None, None),
                    completions=completions,
                    completion_texts=["a", "", "b"],
                    batch_indices=[0, 0, 1],
                    advantages=mx.array([1.0, -1.0, 2.0]),
                    grpo_loss_type=variant,
                    importance_sampling_level=level,
                    beta=0.1,
                )
                compute = nn.value_and_grad(model, grpo.grpo_loss)
                (full_loss, full_tokens, full_metrics), full_grad = compute(
                    model, **kwargs
                )
                (chunk_loss, chunk_tokens, chunk_metrics), chunk_grad = (
                    grpo._grpo_value_and_grad(compute, model, 1, **kwargs)
                )
                self.assertAlmostEqual(chunk_loss.item(), full_loss.item(), places=6)
                self.assertEqual(chunk_tokens.item(), full_tokens.item())
                self.assertTrue(
                    mx.allclose(
                        chunk_grad["weight"], full_grad["weight"], atol=1e-6
                    ).item()
                )
                for key, value in full_metrics.items():
                    self.assertAlmostEqual(
                        chunk_metrics[key].item(), value.item(), places=6, msg=key
                    )
                eval_loss, eval_tokens, eval_metrics = grpo._grpo_microbatches(
                    grpo.grpo_loss, model, 2, **kwargs
                )
                self.assertAlmostEqual(eval_loss.item(), full_loss.item(), places=6)
                self.assertEqual(eval_tokens.item(), full_tokens.item())
                for key, value in full_metrics.items():
                    self.assertAlmostEqual(
                        eval_metrics[key].item(), value.item(), places=6, msg=key
                    )

    def test_reference_is_not_evaluated_when_beta_is_zero(self):
        def forbidden(_):
            raise AssertionError("reference must not run")

        loss, _, metrics = grpo.grpo_loss(
            TableModel(),
            forbidden,
            ([[1]], None, None, None, None),
            [mx.array([0])],
            batch_indices=[0],
            advantages=mx.array([1.0]),
            beta=0,
        )
        self.assertEqual(loss.item(), -1.0)
        self.assertEqual(metrics["kl"].item(), 0.0)


class GRPORewardsTest(unittest.TestCase):
    def calculate(self, funcs, **kwargs):
        return grpo.calculate_rewards_and_advantages(
            funcs,
            ["p"] * 3,
            ["a", "b", "c"],
            ["x"] * 3,
            ["math"] * 3,
            [4, 2, 4],
            [2, 4],
            **kwargs,
        )

    def test_rewards_are_called_once_with_types_and_keep_group_alignment(self):
        calls = []

        def reward(**kwargs):
            calls.append(kwargs)
            return [1.0, 9.0, 3.0]

        advantages, metrics = self.calculate([reward])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["types"], ["math"] * 3)
        np.testing.assert_allclose(
            np.array(advantages), [-0.9999, 0, 0.9999], rtol=1e-5
        )
        self.assertAlmostEqual(metrics["reward_mean"].item(), 13 / 3, places=6)

    def test_missing_reward_function_has_zero_coverage_without_nan_metrics(self):
        def absent(**kwargs):
            return None

        def reward(**kwargs):
            return [2.0] * 3

        advantages, metrics = self.calculate([absent, reward])
        self.assertTrue(mx.all(advantages == 0).item())
        self.assertEqual(metrics["absent_coverage"].item(), 0)
        self.assertTrue(all(mx.isfinite(v).item() for v in metrics.values()))

    def test_infinite_rewards_and_weights_are_rejected(self):
        def reward(**kwargs):
            return [float("inf"), 1, 2]

        with self.assertRaisesRegex(ValueError, "infinite reward"):
            self.calculate([reward])
        with self.assertRaisesRegex(ValueError, "weights must be finite"):
            self.calculate([reward], reward_weights=[float("nan")])

    def test_wrong_reward_count_is_rejected(self):
        def reward(**kwargs):
            return [1]

        with self.assertRaisesRegex(ValueError, "one reward per completion"):
            self.calculate([reward])

    def test_non_stop_penalty_replaces_rewards_of_unfinished_completions(self):
        def reward(prompts, completions, answer, types=None):
            return [10.0, 10.0, 0.0, 10.0]

        common = (
            ["p"] * 4,
            ["a", "b", "c", "d"],
            ["x"] * 4,
            [None] * 4,
            [0, 0, 0, 0],
            [0],
        )
        reasons = ["stop", "length", "stop", None]
        advantages, metrics = grpo.calculate_rewards_and_advantages(
            [reward], *common, finish_reasons=reasons, non_stop_penalty=-1.0
        )
        # Rewards become [10, -1, 0, -1] before group normalization.
        expected = np.array([10.0, -1.0, 0.0, -1.0])
        expected = (expected - expected.mean()) / (expected.std() + 1e-4)
        np.testing.assert_allclose(np.array(advantages), expected, rtol=1e-6)
        self.assertAlmostEqual(metrics["non_stop_ratio"].item(), 0.5)
        self.assertAlmostEqual(metrics["total_rewards_mean"].item(), 2.0)

        # Finish reasons alone only report the ratio; rewards are untouched.
        unpenalized, metrics = grpo.calculate_rewards_and_advantages(
            [reward], *common, finish_reasons=reasons
        )
        self.assertAlmostEqual(metrics["total_rewards_mean"].item(), 7.5)
        self.assertAlmostEqual(metrics["non_stop_ratio"].item(), 0.5)

    def test_non_stop_penalty_rejects_inconsistent_configuration(self):
        def reward(prompts, completions, answer, types=None):
            return [1.0, 2.0]

        common = (["p", "p"], ["a", "b"], ["x", "x"], [None, None], [0, 0], [0])
        cases = (
            ({"non_stop_penalty": 0.0}, "requires finish_reasons"),
            (
                {"finish_reasons": ["stop", "stop"], "non_stop_penalty": float("nan")},
                "must be finite",
            ),
            ({"finish_reasons": ["stop"]}, "one entry per completion"),
        )
        for kwargs, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                grpo.calculate_rewards_and_advantages([reward], *common, **kwargs)


class GRPOLifecycleTest(unittest.TestCase):
    def test_evaluation_bounds_scoring_batch_size(self):
        sizes = []

        class RecordingModel(TableModel):
            def __call__(self, inputs):
                sizes.append(inputs.shape[0])
                return super().__call__(inputs)

        model = RecordingModel()

        def reward(**kwargs):
            return [1.0, 2.0, 3.0] * 2

        with patch.object(
            grpo,
            "generate_grpo",
            return_value=([mx.array([0])] * 6, ["a"] * 6, [0, 0, 0, 1, 1, 1]),
        ):
            loss, count, metrics = grpo.evaluate_grpo(
                model,
                None,
                [([1], [], "p", "a"), ([2], [], "q", "b")],
                None,
                2,
                1,
                0.0,
                0.2,
                None,
                3,
                8,
                4,
                0.8,
                1.0,
                0,
                0.0,
                reward_funcs=[reward],
            )
        self.assertEqual(sizes, [2, 2, 2])
        self.assertAlmostEqual(loss, 0.0, places=6)
        self.assertEqual(count.item(), 6)
        self.assertAlmostEqual(metrics["reward_mean"], 2.0, places=6)
        self.assertTrue(model.training)

    def test_generation_preserves_tokens_order_and_closes_generator(self):
        model = TableModel()

        class Tokenizer:
            eos_token_ids = {2}

            def encode(self, text, add_special_tokens=False):
                self.assert_text = text
                return [0, 1]

            def decode(self, tokens):
                return repr(tokens)

        class Generator:
            closed = False

            def __init__(self, model, **kwargs):
                self.options = kwargs

            def insert(self, prompts, max_tokens, *, caches=None, all_tokens=None):
                self.once = False
                return [10, 20]

            def next_generated(self):
                if self.once:
                    return []
                self.once = True
                return [
                    SimpleNamespace(uid=20, token=1),
                    SimpleNamespace(uid=10, token=2),
                ]

            def close(self):
                Generator.closed = True

        with patch.object(grpo, "BatchGenerator", Generator):
            tokens, texts, indices = grpo.generate_grpo(
                model, Tokenizer(), [[1]], 4, 2, 1, "</answer>", 0.8, 0.95, 2, 0
            )
        self.assertEqual([t.tolist() for t in tokens], [[2], [1]])
        self.assertEqual(texts, ["[]", "[1]"])
        self.assertEqual(indices, [0, 0])
        self.assertTrue(Generator.closed)
        self.assertTrue(model.training)

    def test_real_batched_generation_with_tiny_transformer(self):
        from mlx_lm.models.qwen2 import Model, ModelArgs

        mx.random.seed(7)
        model = Model(
            ModelArgs(
                model_type="qwen2",
                hidden_size=16,
                num_hidden_layers=1,
                intermediate_size=32,
                num_attention_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=8,
                num_key_value_heads=2,
            )
        )
        tokenizer = SimpleNamespace(eos_token_ids=set(), decode=lambda ids: str(ids))
        tokens, texts, indices = grpo.generate_grpo(
            model, tokenizer, [[1, 2]], 3, 2, 1, None, 0.0, 1.0, 0, 0.0
        )
        self.assertEqual(indices, [0, 0])
        self.assertEqual([t.size for t in tokens], [3, 3])
        self.assertEqual(tokens[0].tolist(), tokens[1].tolist())
        self.assertEqual(texts[0], str(tokens[0].tolist()))
        loss, count, metrics = grpo.grpo_loss(
            model,
            None,
            ([[1, 2]], None, None, None, None),
            tokens,
            batch_indices=indices,
            advantages=mx.array([1.0, -1.0]),
        )
        self.assertTrue(mx.isfinite(loss).item())
        self.assertEqual(count.item(), 6)
        self.assertEqual(metrics["kl"].item(), 0)

    def test_evaluation_restores_training_mode_for_empty_completions(self):
        model = TableModel()

        def reward(**kwargs):
            return [1.0]

        with patch.object(
            grpo,
            "generate_grpo",
            return_value=([mx.array([], dtype=mx.int32)], [""], [0]),
        ):
            loss, count, metrics = grpo.evaluate_grpo(
                model,
                None,
                [([1], [], "prompt", "answer")],
                None,
                1,
                1,
                0.0,
                0.2,
                None,
                1,
                8,
                4,
                0.8,
                1.0,
                0,
                0.0,
                reward_funcs=[reward],
            )
        self.assertEqual(loss, 0)
        self.assertEqual(count.item(), 0)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertTrue(model.training)

    def test_batch_iterator_rejects_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "Dataset must"):
            next(grpo.iterate_grpo_batches([], 1, 8))

    def test_batch_iterator_truncates_prompts_to_max_seq_length(self):
        dataset = [
            ([1, 2, 3, 4, 5], [], "long-1", "answer"),
            ([6, 7, 8, 9], [], "long-2", "answer"),
        ]
        world = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        with patch.object(grpo.mx.distributed, "init", return_value=world):
            batch = next(grpo.iterate_grpo_batches(dataset, 2, 3))

        self.assertEqual(batch[0], [[1, 2, 3], [6, 7, 8]])
        self.assertEqual(batch[2], ["long-1", "long-2"])

    def test_batch_iterator_rejects_non_positive_max_seq_length(self):
        dataset = [([1], [], "prompt", "answer")]
        with self.assertRaisesRegex(ValueError, "max_seq_length must be positive"):
            next(grpo.iterate_grpo_batches(dataset, 1, 0))

    def test_batch_iterator_preserves_reward_metadata_after_truncation(self):
        dataset = [
            ([1, 2, 3, 4], [9, 10], "prompt", "reference", "math"),
        ]
        world = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
        with patch.object(grpo.mx.distributed, "init", return_value=world):
            batch = next(grpo.iterate_grpo_batches(dataset, 1, 2))

        self.assertEqual(batch[0], [[1, 2]])
        self.assertEqual(batch[1], [[9, 10]])
        self.assertEqual(batch[2:], (["prompt"], ["reference"], ["math"]))

    def test_workers_receive_distinct_rows(self):
        dataset = [([i], [], str(i), "") for i in range(4)]
        for rank in (0, 1):
            world = SimpleNamespace(size=lambda: 2, rank=lambda: rank)
            with patch.object(grpo.mx.distributed, "init", return_value=world):
                batch = next(grpo.iterate_grpo_batches(dataset, 4, 8))
            self.assertEqual(batch[0], [[rank], [rank + 2]])

    def test_training_reuses_iterator_and_flushes_partial_accumulation(self):
        model = TableModel()
        optimizer = optim.SGD(learning_rate=0.01)
        starts = []

        def batches(**kwargs):
            starts.append(1)
            for token in (0, 1, 2):
                yield ([[token]], [[]], [str(token)], ["answer"], None)

        seen = []

        def generate(**kwargs):
            seen.append(kwargs["prompt_tokens"][0][0])
            return [mx.array([0]), mx.array([1])], ["a", "b"], [0, 0]

        def reward(**kwargs):
            return [1.0, 3.0]

        with tempfile.TemporaryDirectory() as directory, patch.object(
            grpo, "generate_grpo", generate
        ):
            args = grpo.GRPOTrainingArgs(
                iters=3,
                batch_size=1,
                group_size=2,
                gradient_accumulation_steps=2,
                steps_per_report=3,
                steps_per_save=10,
                beta=0,
                adapter_file=Path(directory) / "adapter.safetensors",
            )
            grpo.train_grpo(
                model,
                None,
                None,
                optimizer,
                [],
                reward_funcs=[reward],
                args=args,
                iterate_batches=batches,
            )
        self.assertEqual(starts, [1])
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(optimizer.step.item(), 2)
        self.assertTrue(mx.all(mx.isfinite(model.weight)).item())

    def _scripted_generation(self, script, end_token):
        """Run generate_grpo over a generator that emits ``script`` for one uid."""
        pieces = {
            5: "Answer: 4 </",
            6: "answer>",
            7: " trailing",
            8: "</answer>\nmore",
        }

        class Tokenizer:
            eos_token_ids = {2}

            def encode(self, text, add_special_tokens=False):
                # The standalone tokenization never appears in ``script``.
                return [9]

            def decode(self, tokens):
                return "".join(pieces[t] for t in tokens)

        class Generator:
            removed = []

            def __init__(self, model, **kwargs):
                self.position = 0
                self.active = True

            def insert(self, prompts, max_tokens, *, caches=None, all_tokens=None):
                return [10]

            def next_generated(self):
                if not self.active or self.position == len(script):
                    return []
                token = script[self.position]
                self.position += 1
                last = self.position == len(script)
                return [
                    SimpleNamespace(
                        uid=10, token=token, finish_reason="length" if last else None
                    )
                ]

            def remove(self, uids):
                Generator.removed.extend(uids)
                self.active = False

            def close(self):
                pass

        with patch.object(grpo, "BatchGenerator", Generator):
            tokens, texts, _ = grpo.generate_grpo(
                TableModel(), Tokenizer(), [[1]], 8, 1, 1, end_token, 0.8, 1.0, 0, 0.0
            )
        return [t.tolist() for t in tokens], texts, Generator.removed

    def test_end_token_split_across_tokens_stops_generation(self):
        tokens, texts, removed = self._scripted_generation([5, 6, 7], "</answer>")
        self.assertEqual(tokens, [[5, 6]])
        self.assertEqual(texts, ["Answer: 4 </answer>"])
        self.assertEqual(removed, [10])

    def test_reward_text_ends_at_the_end_token(self):
        tokens, texts, _ = self._scripted_generation([8, 7], "</answer>")
        self.assertEqual(tokens, [[8]])
        self.assertEqual(texts, ["</answer>"])

    def test_end_token_on_the_last_allowed_token_is_still_cut(self):
        tokens, texts, removed = self._scripted_generation([7, 8], "</answer>")
        self.assertEqual(tokens, [[7, 8]])
        self.assertEqual(texts, [" trailing</answer>"])
        self.assertEqual(removed, [])  # the stream already finished on length

    def test_without_end_token_generation_runs_to_the_limit(self):
        tokens, texts, removed = self._scripted_generation([5, 6, 7], None)
        self.assertEqual(tokens, [[5, 6, 7]])
        self.assertEqual(texts, ["Answer: 4 </answer> trailing"])
        self.assertEqual(removed, [])

    def _generation_with_reasons(self, scripts):
        """generate_grpo over uids whose (token, finish_reason) steps are scripted."""

        class Tokenizer:
            eos_token_ids = {2}

            def encode(self, text, add_special_tokens=False):
                return [9]

            def decode(self, tokens):
                pieces = {1: "x", 2: "", 5: "</", 6: "answer>"}
                return "".join(pieces[t] for t in tokens)

        class Generator:
            def __init__(self, model, **kwargs):
                self.steps = {uid: list(steps) for uid, steps in scripts.items()}

            def insert(self, prompts, max_tokens, *, caches=None, all_tokens=None):
                return list(self.steps)

            def next_generated(self):
                out = []
                for uid, steps in self.steps.items():
                    if steps:
                        token, reason = steps.pop(0)
                        out.append(
                            SimpleNamespace(uid=uid, token=token, finish_reason=reason)
                        )
                return out

            def remove(self, uids):
                for uid in uids:
                    self.steps[uid] = []

            def close(self):
                pass

        with patch.object(grpo, "BatchGenerator", Generator):
            return grpo.generate_grpo(
                TableModel(),
                Tokenizer(),
                [[1]],
                8,
                len(scripts),
                1,
                "</answer>",
                0.8,
                1.0,
                0,
                0.0,
                return_finish_reasons=True,
            )

    def test_generation_reports_finish_reasons(self):
        tokens, texts, indices, reasons = self._generation_with_reasons(
            {
                10: [(1, None), (2, "stop")],  # EOS
                11: [(5, None), (6, None), (1, None)],  # split delimiter
                12: [(1, None), (1, "length")],  # ran out of tokens
            }
        )
        self.assertEqual(reasons, ["stop", "stop", "length"])
        self.assertEqual([t.tolist() for t in tokens], [[1, 2], [5, 6], [1, 1]])

    def test_training_penalizes_non_stop_completions_only_when_enabled(self):
        calls, seen = [], []
        real = grpo.calculate_rewards_and_advantages

        def recording(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        def generate(**kwargs):
            calls.append(kwargs)
            out = ([mx.array([0]), mx.array([1])], ["a", "b"], [0, 0])
            return (
                out + (["stop", "length"],)
                if kwargs.get("return_finish_reasons")
                else out
            )

        def reward(**kwargs):
            return [1.0, 3.0]

        def batches(**kwargs):
            while True:
                yield ([[0]], [[]], ["0"], ["answer"], None)

        for penalty in (None, -5.0):
            with tempfile.TemporaryDirectory() as directory, patch.object(
                grpo, "generate_grpo", generate
            ), patch.object(grpo, "calculate_rewards_and_advantages", recording):
                args = grpo.GRPOTrainingArgs(
                    iters=1,
                    batch_size=1,
                    group_size=2,
                    steps_per_report=1,
                    steps_per_save=10,
                    beta=0,
                    non_stop_penalty=penalty,
                    adapter_file=Path(directory) / "adapter.safetensors",
                )
                grpo.train_grpo(
                    TableModel(),
                    None,
                    None,
                    optim.SGD(learning_rate=0.01),
                    [],
                    reward_funcs=[reward],
                    args=args,
                    iterate_batches=batches,
                )
        self.assertNotIn("return_finish_reasons", calls[0])
        self.assertIsNone(seen[0]["non_stop_penalty"])
        self.assertIs(calls[1]["return_finish_reasons"], True)
        self.assertEqual(seen[1]["finish_reasons"], ["stop", "length"])
        self.assertEqual(seen[1]["non_stop_penalty"], -5.0)

    def test_non_stop_ratio_is_printed_in_the_training_report(self):
        def generate(**kwargs):
            out = ([mx.array([0]), mx.array([1])], ["a", "b"], [0, 0])
            return (
                out + (["stop", "length"],)
                if kwargs.get("return_finish_reasons")
                else out
            )

        def reward(**kwargs):
            return [1.0, 3.0]

        def batches(**kwargs):
            while True:
                yield ([[0]], [[]], ["0"], ["answer"], None)

        reports = {}
        for penalty in (None, -5.0):
            with tempfile.TemporaryDirectory() as directory, patch.object(
                grpo, "generate_grpo", generate
            ), patch.object(grpo.tqdm, "write") as write:
                args = grpo.GRPOTrainingArgs(
                    iters=1,
                    batch_size=1,
                    group_size=2,
                    steps_per_report=1,
                    steps_per_save=10,
                    beta=0,
                    non_stop_penalty=penalty,
                    adapter_file=Path(directory) / "adapter.safetensors",
                )
                grpo.train_grpo(
                    TableModel(),
                    None,
                    None,
                    optim.SGD(learning_rate=0.01),
                    [],
                    reward_funcs=[reward],
                    args=args,
                    iterate_batches=batches,
                )
            reports[penalty] = "".join(str(c.args[0]) for c in write.call_args_list)
        self.assertIn("Did not stop: 50.0%", reports[-5.0])
        self.assertNotIn("Did not stop", reports[None])

    def test_evaluation_applies_the_non_stop_penalty(self):
        calls, seen = [], []
        real = grpo.calculate_rewards_and_advantages

        def recording(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        def generate(**kwargs):
            calls.append(kwargs)
            out = ([mx.array([0]), mx.array([1])], ["a", "b"], [0, 0])
            return (
                out + (["stop", "length"],)
                if kwargs.get("return_finish_reasons")
                else out
            )

        def reward(**kwargs):
            return [1.0, 3.0]

        with patch.object(grpo, "generate_grpo", generate), patch.object(
            grpo, "calculate_rewards_and_advantages", recording
        ):
            _, _, metrics = grpo.evaluate_grpo(
                TableModel(),
                None,
                [([1], [], "p", "a")],
                None,
                1,
                1,
                0.0,
                0.2,
                None,
                2,
                8,
                4,
                0.8,
                1.0,
                0,
                0.0,
                reward_funcs=[reward],
                non_stop_penalty=-5.0,
            )
        self.assertIs(calls[0]["return_finish_reasons"], True)
        self.assertEqual(seen[0]["finish_reasons"], ["stop", "length"])
        self.assertEqual(seen[0]["non_stop_penalty"], -5.0)
        self.assertAlmostEqual(metrics["non_stop_ratio"], 0.5, places=6)

    def test_cli_and_config_default_non_stop_penalty(self):
        from mlx_lm_lora import train

        self.assertIsNone(train.CONFIG_DEFAULTS["non_stop_penalty"])
        parsed = train.build_parser().parse_args(["--non-stop-penalty", "0.0"])
        self.assertEqual(parsed.non_stop_penalty, 0.0)


if __name__ == "__main__":
    unittest.main()
