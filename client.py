# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Jss Environment Client."""
from typing import Dict, Optional

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

try:
    from .models import JssAction, JssObservation
except ImportError:
    from models import JssAction, JssObservation

    
class JssEnv(EnvClient[JssAction, JssObservation, State]):
    """
    Client for the Job Shop Scheduling Environment.

    Maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> with JssEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.current_time_step)   # 0
        ...     print(result.observation.num_legal_actions)   # == num_jobs
        ...
        ...     result = client.step(JssAction(job_index=0))
        ...     print(result.observation.action_mask)
        ...     print(result.done)

    Example with Docker:
        >>> client = JssEnv.from_docker_image("jss-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(JssAction(job_index=0))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: JssAction) -> Dict:
        """
        Convert JssAction to JSON payload for the step message.

        Args:
            action: JssAction with job_index (0…num_jobs = no-op)

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "job_index": action.job_index,
        }

    def _parse_result(self, payload: Dict) -> StepResult[JssObservation]:
        """
        Parse server response into StepResult[JssObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult containing a JssObservation
        """
        obs_data = payload.get("observation", {})

        observation = JssObservation(
            # ── core observation ──────────────────────────────────────
            action_mask=obs_data.get("action_mask", []),
            real_obs=obs_data.get("real_obs", []),
            # ── scalar context ────────────────────────────────────────
            current_time_step=obs_data.get("current_time_step", 0),
            num_legal_actions=obs_data.get("num_legal_actions", 0),
            num_legal_machines=obs_data.get("num_legal_machines", 0),
            makespan_so_far=obs_data.get("makespan_so_far", None),
            # ── openenv base fields ───────────────────────────────────
            done=payload.get("done", False),
            reward=payload.get("reward", 0.0),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )