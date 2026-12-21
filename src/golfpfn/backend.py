"""Array operations for code that runs on both torch and PyTensor.

The simulator generates data in torch; the Tier S reference model (`models/bayes`) evaluates the
same functions on PyTensor variables. Code meant for both takes an `ops` argument and uses only
these functions, arithmetic operators, `@`, `.mT` and indexing. `TORCH` keeps torch's own calls,
so results on torch are unchanged by going through here.
"""

from collections.abc import Sequence
from typing import Any


class TorchOps:
    import torch as _t

    sin, cos, asin, atan2 = _t.sin, _t.cos, _t.asin, _t.atan2
    sqrt, exp, log = _t.sqrt, _t.exp, _t.log
    minimum, maximum, where = _t.minimum, _t.maximum, _t.where

    def asarray(self, x: Any) -> Any:
        return self._t.as_tensor(x, dtype=self._t.float64)

    def clip(self, x: Any, low: float, high: float) -> Any:
        return x.clamp(low, high)

    def stack(self, xs: Sequence[Any], axis: int) -> Any:
        return self._t.stack(list(xs), dim=axis)

    def sum(self, x: Any, axis: int, keepdims: bool = False) -> Any:
        return x.sum(axis, keepdim=keepdims)

    def norm(self, x: Any) -> Any:
        """Euclidean norm over the last axis."""
        return x.norm(dim=-1)

    def cross(self, a: Any, b: Any) -> Any:
        return self._t.linalg.cross(a, b)

    def solve(self, a: Any, b: Any) -> Any:
        """Solve a x = b for vectors b (last axis), batched over the leading axes."""
        return self._t.linalg.solve(a, b[..., None])[..., 0]

    def eye(self, n: int) -> Any:
        return self._t.eye(n, dtype=self._t.float64)

    def zeros_like(self, x: Any) -> Any:
        return self._t.zeros_like(x)

    def broadcast(self, *xs: Any) -> list[Any]:
        return list(self._t.broadcast_tensors(*xs))


class PytensorOps:
    def __init__(self) -> None:
        import pytensor.tensor as pt

        self._pt = pt
        self.sin, self.cos, self.asin, self.atan2 = pt.sin, pt.cos, pt.arcsin, pt.arctan2
        self.sqrt, self.exp, self.log = pt.sqrt, pt.exp, pt.log
        self.minimum, self.maximum, self.where = pt.minimum, pt.maximum, pt.switch

    def asarray(self, x: Any) -> Any:
        if hasattr(x, "detach"):  # a torch tensor: a constant here
            x = x.detach().cpu().numpy()
        return self._pt.as_tensor_variable(x, dtype="float64")

    def clip(self, x: Any, low: float, high: float) -> Any:
        return self._pt.clip(x, low, high)

    def stack(self, xs: Sequence[Any], axis: int) -> Any:
        return self._pt.stack(list(xs), axis=axis)

    def sum(self, x: Any, axis: int, keepdims: bool = False) -> Any:
        return x.sum(axis=axis, keepdims=keepdims)

    def norm(self, x: Any) -> Any:
        return self._pt.sqrt((x**2).sum(axis=-1))

    def cross(self, a: Any, b: Any) -> Any:
        ax, ay, az = (a[..., i] for i in range(3))
        bx, by, bz = (b[..., i] for i in range(3))
        return self._pt.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], axis=-1)

    def solve(self, a: Any, b: Any) -> Any:
        return self._pt.linalg.solve(a, b[..., None])[..., 0]

    def eye(self, n: int) -> Any:
        return self._pt.eye(n, dtype="float64")

    def zeros_like(self, x: Any) -> Any:
        return self._pt.zeros_like(x)

    def broadcast(self, *xs: Any) -> list[Any]:
        return list(self._pt.broadcast_arrays(*xs))


TORCH = TorchOps()
