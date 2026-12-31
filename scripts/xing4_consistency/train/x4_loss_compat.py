"""Preserve the auxiliary loss tensor for the MF 1.9 native MTP autograd function."""
import ast
from contextlib import contextmanager
import hashlib
import inspect
from textwrap import dedent
from unittest.mock import patch

import mindspore as ms
from x4_layout import require


@contextmanager
def native_mtp_scale(enabled, meta):
    if not enabled or hasattr(ms.Tensor, "detach"):
        yield
        return
    from mindformers.pynative.transformers.multi_token_prediction import _MTPLossAutoScaler
    src = dedent(inspect.getsource(_MTPLossAutoScaler.forward))
    body = ast.parse(src).body[0].body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    expected = ast.parse("ctx.mtp_loss = mtp_loss.detach()\nreturn output").body
    require([ast.dump(x) for x in body] == [ast.dump(x) for x in expected],
            "unrecognized MTP autograd implementation")
    require(ms.__version__ == "2.11.0", "unexpected version for loss storage compatibility")
    record = dict(provider="mindspore.ops.stop_gradient", calls=0,
                  native_source=hashlib.sha256(src.encode()).hexdigest())
    meta["mtp_scale_compat"] = record

    def store_detached(ctx, output, mtp_loss):
        ctx.mtp_loss = ms.ops.stop_gradient(mtp_loss)
        record["calls"] += 1
        require(ctx.mtp_loss.shape == mtp_loss.shape and ctx.mtp_loss.dtype == mtp_loss.dtype,
                "MTP loss changed type")
        return output

    # Keep the original loss, forward output, _Function.apply and backward.
    with patch.object(_MTPLossAutoScaler, "forward", staticmethod(store_detached)):
        yield
    require(record["calls"] == 1, "missing or duplicate MTP autograd function")
