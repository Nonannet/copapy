"""Controllers for periodic tasks. Like the time dependent operations
(cp.delay, cp.integrate, cp.rate, cp.feedback) they are functions of signals
without side effects: their state is kept in the memory of the task computing
them, the time step is the period of the task (cp.dt) or a given dt.

Gains and limits can be numbers or copapy values; values can be changed by
tg.write_value while the task is running (e.g. for tuning).
"""
from ._controller import (
    pid,
)

__all__ = [
    "pid",
]
