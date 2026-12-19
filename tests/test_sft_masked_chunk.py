import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm_lora.trainer.sft_trainer import chunked_nll_loss, default_loss, dft_loss


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.head = nn.Linear(8, 16)

    def __call__(self, x, cache=None):
        return self.head(self.embed(x))


class FullyMaskedChunkTest(unittest.TestCase):
    """--mask-prompt with --efficient-long-context on a prompt longer than the
    512-token chunk: the first chunk lies entirely inside the masked prompt, so
    it has zero target tokens. The loss used to be 0/0 = NaN, and the NaN
    gradient was then written into the adapter by the optimizer update."""

    def _masked_chunk(self):
        batch = mx.arange(1, 7)[None, :]
        # (prompt offset, length): the prompt covers every target in the chunk
        lengths = mx.array([[10, 12]])
        return batch, lengths

    def test_loss_is_finite_with_no_target_tokens(self):
        batch, lengths = self._masked_chunk()
        for loss_fn in (default_loss, chunked_nll_loss, dft_loss):
            with self.subTest(loss_fn=loss_fn.__name__):
                loss, ntoks = loss_fn(_TinyLM(), batch, lengths)
                self.assertEqual(ntoks.item(), 0)
                self.assertEqual(loss.item(), 0.0)

    def test_gradient_is_finite_with_no_target_tokens(self):
        batch, lengths = self._masked_chunk()
        model = _TinyLM()
        (_, _), grads = nn.value_and_grad(model, default_loss)(model, batch, lengths)
        for name, g in tree_flatten(grads):
            self.assertTrue(mx.all(mx.isfinite(g)).item(), name)


if __name__ == "__main__":
    unittest.main()
