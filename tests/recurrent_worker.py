"""Subprocess worker for ``test_recurrent_patch``.

The recurrent patches rebind functions inside the installed ``mlx_lm`` for the
rest of the process, so every scenario runs in a fresh interpreter.  Usage:
``python tests/recurrent_worker.py <arch> <mode>``; prints one JSON object.

Modes: ``fast`` (``enable_fast_vjps``), ``safe`` (``enable_memory_safe_recurrences``),
``safe_nofast`` (same, with the fast MLX op hidden), ``op_mask`` (direct call of
``gated_delta_update`` with a mask).
"""

import importlib
import json
import sys
import warnings

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm_lora.mlx_lm_compat import gated_delta_module
from mlx_lm_lora.recurrent_patch import (
    enable_memory_safe_recurrences,
    model_uses_recurrence,
)
from mlx_lm_lora.trainer.fast_vjp import enable_fast_vjps

arch, mode = sys.argv[1], sys.argv[2]
calls = {"fast_op": 0, "ops_steps": 0}

real_fast = getattr(mx.fast, "gated_delta_update", None)


def counted_fast(*args, **kwargs):
    calls["fast_op"] += 1
    return real_fast(*args, **kwargs)


if real_fast is not None:
    mx.fast.gated_delta_update = counted_fast

owner = gated_delta_module()
real_step = owner._gated_delta_step_ops


def counted_step(*args, **kwargs):
    calls["ops_steps"] += 1
    return real_step(*args, **kwargs)


owner._gated_delta_step_ops = counted_step


def reset():
    for key in calls:
        calls[key] = 0


def install():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if mode == "fast":
            return bool(enable_fast_vjps())
        if mode == "safe_nofast":
            mx.fast.gated_delta_update = None
        enable_memory_safe_recurrences(chunk_size=8)
        return True


def tiny_model():
    module = importlib.import_module(f"mlx_lm.models.{arch}")
    text = dict(
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=512,
        rms_norm_eps=1e-6,
        intermediate_size=256,
        rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        tie_word_embeddings=False,
        eos_token_id=1,
    )
    if arch == "qwen4_exp":
        text.update(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            hc_count=2,
            hc_lowrank=8,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=16,
            indexer_compress_ratio=2,
            ngram_size=2,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            ple_embed_dim=16,
            ple_layer_ids=[1, 3],
        )
    config = {"model_type": arch, "text_config": text, "tie_word_embeddings": False}
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict(config))
    mx.eval(model.parameters())
    return model


def loss_and_grads(model, tokens):
    model.train()
    loss, grads = nn.value_and_grad(
        model, lambda m: m(tokens).astype(mx.float32).square().mean()
    )(model)
    flat = dict(tree_flatten(grads))
    mx.eval(loss, flat)
    return loss, flat


def max_rel_diff(a, b):
    scale = max(float(mx.abs(a).max()), 1e-8)
    return float(mx.abs(a - b).max()) / scale


out = {"arch": arch, "mode": mode}

if mode == "op_mask":
    # Direct op-level check of the masked fallback: mask present, no fast op.
    mx.random.seed(1)
    batch, length, heads, dim = 2, 16, 4, 128
    q = mx.random.normal((batch, length, heads, dim))
    k = mx.random.normal((batch, length, heads, dim))
    v = mx.random.normal((batch, length, heads, dim))
    a = mx.random.normal((batch, length, heads))
    b = mx.random.normal((batch, length, heads))
    A_log = mx.random.normal((heads,))
    dt_bias = mx.random.normal((heads,))
    mask = mx.arange(length)[None, :] < mx.array([[length], [length - 5]])

    def call():
        return owner.gated_delta_update(
            q, k, v, a, b, A_log, dt_bias, None, mask, use_kernel=False
        )

    expected, _ = call()
    mx.eval(expected)
    out["installed"] = install()
    reset()
    actual, _ = call()
    mx.eval(actual)
    out["calls"] = dict(calls)
    out["max_rel_diff"] = max_rel_diff(expected, actual)
    print(json.dumps(out))
    sys.exit(0)

model = tiny_model()
tokens = mx.random.randint(0, 500, (1, 32))
out["uses_recurrence"] = model_uses_recurrence(model)

reset()
base_loss, base_grads = loss_and_grads(model, tokens)
out["baseline_calls"] = dict(calls)

out["installed"] = install()
out["checkpointed_ops"] = (
    owner.gated_delta_ops.__name__ == "checkpointed_gated_delta"
    and getattr(owner, "_mlx_lm_lora_memory_safe", False)
)
reset()
loss, grads = loss_and_grads(model, tokens)
out["patched_calls"] = dict(calls)
out["loss_rel_diff"] = abs(float(loss) - float(base_loss)) / abs(float(base_loss))
out["grad_max_rel_diff"] = max(
    max_rel_diff(base_grads[name], grads[name]) for name in base_grads
)
out["n_grads"] = len(base_grads)
print(json.dumps(out))
