# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Jss Environment.

The jss environment is a simple test environment that echoes back messages.
"""
from typing import List, Optional
from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class JssAction(Action):
    """
    Action for the Job Shop Scheduling environment.

    The action is a single integer representing which job to schedule next,
    or a no-op (wait) action.

    - Values 0 to (num_jobs - 1): Schedule that specific job on its next required machine
    - Value num_jobs: No-op / Wait — do not schedule anything, advance time to next event
    """

    job_index: int = Field(
        ...,
        description=(
            "Index of the job to schedule (0 to num_jobs-1), "
            "or num_jobs to perform a no-op (wait for next time step)."
        ),
        ge=0,
    )


class JssObservation(Observation):
    """
    Observation from the Job Shop Scheduling environment.

    Contains two components:
    1. action_mask  — which actions are currently legal
    2. real_obs     — a (jobs x 7) normalized feature matrix, one row per job
    """

    # ------------------------------------------------------------------
    # action_mask  shape: (num_jobs + 1,)
    # ------------------------------------------------------------------
    action_mask: List[bool] = Field(
        default_factory=list,
        description=(
            "Boolean mask of length (num_jobs + 1). "
            "True  → the corresponding action is legal right now. "
            "False → the action must not be chosen. "
            "The last element corresponds to the no-op (wait) action."
        ),
    )

    # ------------------------------------------------------------------
    # real_obs  shape: (num_jobs, 7)  — all values normalized to [0, 1]
    # ------------------------------------------------------------------
    real_obs: List[List[float]] = Field(
        default_factory=list,
        description=(
            "2-D list of shape (num_jobs, 7). "
            "Each row describes one job with 7 normalized features (see below)."
        ),
    )

    # ------------------------------------------------------------------
    # Scalar context fields (mirrors JssEnv attributes; useful for
    # logging, debugging, and building richer agents)
    # ------------------------------------------------------------------
    current_time_step: int = Field(
        default=0,
        description="Current simulation time step.",
    )
    num_legal_actions: int = Field(
        default=0,
        description="Number of currently legal actions (excluding no-op).",
    )
    num_legal_machines: int = Field(
        default=0,
        description="Number of machines that currently have at least one legal job.",
    )
    makespan_so_far: Optional[float] = Field(
        default=None,
        description=(
            "Makespan of the completed schedule (only set when the episode is done)."
        ),
    )

    # ------------------------------------------------------------------
    # Human-readable feature legend (kept as a class-level docstring
    # so agents and tools can introspect it)
    # ------------------------------------------------------------------
    """
    real_obs column legend
    ──────────────────────────────────────────────────────────────────
    col 0  is_legal            1.0 if job can be scheduled now, else 0.0
    col 1  time_left_current   Remaining time of running op / max_time_op
    col 2  op_progress         Current op index / total machines
    col 3  total_work_done     Cumulative op time completed / max_time_jobs
    col 4  machine_wait        Time until needed machine is free / max_time_op
    col 5  idle_time_last_op   Idle time since last op finished / sum_op
    col 6  total_idle_time     Cumulative idle time for this job / sum_op
    ──────────────────────────────────────────────────────────────────
    All values are in [0.0, 1.0].
    """
