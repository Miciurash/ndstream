"""ndstream: N-dimensional arrays whose first axis may never end.

Write numeric logic once and run it on stored history or on a live feed.
"""

import numpy as _np

from ._core import (
    UNBOUNDED,
    NdStream,
    ShapeError,
    UnboundedError,
    apply,
    array,
    lift,
    spec,
    stream,
)

__version__ = "0.1.0"


def _ufunc(fn):
    def wrapped(*args):
        return apply(fn, *args)

    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = f"Elementwise ``numpy.{fn.__name__}`` over streams and constants."
    return wrapped


sqrt = _ufunc(_np.sqrt)
exp = _ufunc(_np.exp)
log = _ufunc(_np.log)
absolute = _ufunc(_np.absolute)
minimum = _ufunc(_np.minimum)
maximum = _ufunc(_np.maximum)
where = _ufunc(_np.where)

__all__ = [
    "UNBOUNDED",
    "NdStream",
    "ShapeError",
    "UnboundedError",
    "apply",
    "array",
    "lift",
    "spec",
    "stream",
    "sqrt",
    "exp",
    "log",
    "absolute",
    "minimum",
    "maximum",
    "where",
]
