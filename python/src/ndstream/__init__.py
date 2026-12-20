"""ndstream: N-dimensional arrays whose first axis may never end.

Write numeric logic once and run it on stored history or on a live feed.
"""

from ._core import (
    UNBOUNDED,
    Explanation,
    NdStream,
    ShapeError,
    UnboundedError,
    absolute,
    apply,
    array,
    exp,
    explain,
    lift,
    log,
    maximum,
    minimum,
    spec,
    sqrt,
    stack,
    stream,
    where,
)
from ._time import BAR_FIELDS, bars
from ._engine import EngineFallbackWarning, engine_info, use_engine

__version__ = "0.4.0"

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
    "stack",
    "bars",
    "BAR_FIELDS",
    "explain",
    "Explanation",
    "EngineFallbackWarning",
]
