# SPDX-License-Identifier: Apache-2.0
"""Unrolled software pipeline helper for tiled GPU loops."""

from __future__ import annotations

import flydsl.expr as fx


def pipelined(steps: int, depth: int, issue, compute) -> None:
    """Unrolled software pipeline over ``steps``: ``issue(k)`` starts step ``k``'s loads and returns their
    values, ``compute(k, loaded)`` uses them.  Step ``k + depth - 1`` is issued before step ``k`` computes, so
    ``depth`` steps of loads are in flight at the MFMAs (``depth = 1`` issues and uses a step back to back)."""

    ring = [issue(k) for k in range(min(depth - 1, steps))]
    for k in range(steps):
        if k + depth - 1 < steps:
            ring.append(issue(k + depth - 1))
            fx.rocdl.sched_barrier(
                0
            )  # keep the loads where they are issued: the scheduler sinks them to their use
        compute(k, ring.pop(0))
