"""ndstream: N-dimensional arrays whose first axis may never end.

Write numeric logic once and run it on stored history or on a live feed.
"""

from ._core import (
    UNBOUNDED,
    NdStream,
    ShapeError,
    UnboundedError,
    absolute,
    apply,
    array,
    exp,
    lift,
    log,
    maximum,
    minimum,
    spec,
    sqrt,
    stream,
    where,
)
from ._engine import engine_info, use_engine

__version__ = "0.2.0"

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
    "use_engine",
    "engine_info",
]
