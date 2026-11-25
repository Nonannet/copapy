from typing import Any, Callable, TypeAlias, TypeVar

TNum = TypeVar("TNum", int, float)
U = TypeVar("U", int, float)

BinOp: TypeAlias = Callable[[Any, Any], Any]
"""Element-wise binary operation"""
