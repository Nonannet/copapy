"""
Backend module for Copapy: contains internal data types
and give access to compiler internals and debugging tools.
"""

from ._target import add_read_value_remote
from ._basic_types import Net, Op, Node, HeadNode, Constant, Input, Store, stencil_db_from_package
from ._math import get_42
from ._compiler import compile_to_dag, \
    stable_toposort, get_const_nets, get_all_dag_edges, add_load_ops, get_all_dag_edges_between, \
    add_store_ops, get_dag_stats, canonicalize

__all__ = [
    "add_read_value_remote",
    "Net",
    "Op",
    "Node",
    "HeadNode",
    "Constant",
    "Input",
    "Store",
    "compile_to_dag",
    "stable_toposort",
    "get_const_nets",
    "get_all_dag_edges",
    "get_all_dag_edges_between",
    "add_load_ops",
    "add_store_ops",
    "stencil_db_from_package",
    "get_dag_stats",
    "canonicalize",
    "get_42"
]
