# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""
Job Shop Scheduling Environment Implementation.
Full JSS logic rewritten natively in the openenv format.
No Gymnasium dependency — all scheduling logic is self-contained.
"""

import bisect
import datetime
import random
from pathlib import Path
from typing import Optional
from uuid import uuid4

import numpy as np

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import JssAction, JssObservation
except ImportError:
    from models import JssAction, JssObservation


class JssEnvironment(Environment):
    """
    Job Shop Scheduling environment implemented natively in the openenv format.

    Models the JSS problem where:
    - Each job has a fixed sequence of operations
    - Each operation requires a specific machine for a fixed duration
    - Only one job can run on a machine at a time
    - Goal: minimize total completion time (makespan)

    Actions:
        job_index = 0 … (num_jobs - 1)  →  Schedule that job on its next machine
        job_index = num_jobs             →  No-op: wait for the next time event

    Observation:
        action_mask : List[bool]         shape (num_jobs + 1,)
        real_obs    : List[List[float]]  shape (num_jobs, 7) — all values in [0, 1]

        real_obs column legend:
            col 0  is_legal            1.0 if job is schedulable right now
            col 1  time_left_current   Remaining op time / max_time_op
            col 2  op_progress         Current op index / total machines
            col 3  total_work_done     Cumulative completed op time / max_time_jobs
            col 4  machine_wait        Time until needed machine is free / max_time_op
            col 5  idle_time_last_op   Idle time since last op finished / sum_op
            col 6  total_idle_time     Cumulative idle time for this job / sum_op

    Example:
        >>> env = JssEnvironment()
        >>> obs = env.reset()
        >>> print(obs.current_time_step)     # 0
        >>> print(obs.num_legal_actions)     # equals num_jobs at start
        >>> print(obs.action_mask[-1])       # False — no-op illegal at start
        >>>
        >>> action = JssAction(job_index=0)
        >>> obs = env.step(action)
        >>> print(obs.done)                  # False (unless trivial instance)
        >>> print(obs.makespan_so_far)       # None until episode ends
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    # ------------------------------------------------------------------
    # Instance-level constants (set once from the problem file)
    # ------------------------------------------------------------------
    # self.jobs            : int
    # self.machines        : int
    # self.instance_matrix : np.ndarray shape (jobs, machines, 2)
    #                        [job][op] = (machine_id, duration)
    # self.jobs_length     : np.ndarray shape (jobs,) — total duration per job
    # self.max_time_op     : int — longest single operation across all jobs
    # self.max_time_jobs   : int — longest total job duration
    # self.sum_op          : int — sum of ALL operation durations

    def __init__(self, instance_path: Optional[str] = None):
        """
        Initialize the JSS environment and parse the problem instance file.

        Args:
            instance_path: Path to a JSS problem instance file.
                           Format:
                               Line 1  : "<num_jobs> <num_machines>"
                               Lines 2+: pairs "<machine_id> <duration>" per operation
                           Defaults to the bundled 'ta80' instance.
        """
        # ── openenv state ─────────────────────────────────────────────
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._done = False
        self._cumulative_reward = 0.0
        self._reset_count = 0

        # ── resolve instance file ──────────────────────────────────────
        if instance_path is None:
            instance_path = (
                Path(__file__).parent.absolute() / "instances" / "ta80"
            )
        instance_path = Path(instance_path)

        # ── parse problem instance ─────────────────────────────────────
        self.jobs = 0
        self.machines = 0
        self.instance_matrix = None
        self.jobs_length = None
        self.max_time_op = 0
        self.max_time_jobs = 0
        self.sum_op = 0

        with open(instance_path, "r") as f:
            for line_cnt, line_str in enumerate(f, start=1):
                split_data = list(map(int, line_str.split()))
                if line_cnt == 1:
                    self.jobs, self.machines = split_data
                    # shape: (jobs, machines) each cell = (machine_id, duration)
                    self.instance_matrix = np.zeros(
                        (self.jobs, self.machines), dtype=(int, 2)
                    )
                    self.jobs_length = np.zeros(self.jobs, dtype=int)
                else:
                    assert len(split_data) % 2 == 0
                    assert len(split_data) // 2 == self.machines
                    job_nb = line_cnt - 2
                    for i in range(0, len(split_data), 2):
                        machine = split_data[i]
                        duration = split_data[i + 1]
                        self.instance_matrix[job_nb][i // 2] = (machine, duration)
                        self.max_time_op = max(self.max_time_op, duration)
                        self.jobs_length[job_nb] += duration
                        self.sum_op += duration

        self.max_time_jobs = int(max(self.jobs_length))

        # ── sanity checks ──────────────────────────────────────────────
        assert self.max_time_op > 0,          "max_time_op must be > 0"
        assert self.max_time_jobs > 0,        "max_time_jobs must be > 0"
        assert self.jobs > 0,                 "Must have at least 1 job"
        assert self.machines > 1,             "Must have at least 2 machines"
        assert self.instance_matrix is not None

        # ── colors for Gantt rendering (one per machine) ───────────────
        self.colors = [
            tuple(random.random() for _ in range(3))
            for _ in range(self.machines)
        ]

        # ── episode variables (initialized properly in reset()) ────────
        self._init_episode_vars()

    # ==================================================================
    # Private helpers — episode variable initialization
    # ==================================================================

    def _init_episode_vars(self) -> None:
        """Allocate/reset all mutable episode variables to their start values."""

        self.current_time_step = 0
        self.next_time_step: list = []          # sorted list of future event times
        self.next_jobs: list = []               # job corresponding to each future event

        self.nb_legal_actions = self.jobs       # all jobs legal at start
        self.nb_machine_legal = 0

        # Boolean mask: True = action is legal right now
        # Index 0…jobs-1 = job actions; index jobs = no-op
        self.legal_actions = np.ones(self.jobs + 1, dtype=bool)
        self.legal_actions[self.jobs] = False   # no-op illegal at start

        # solution[job][op] = start time of that operation (-1 = not yet scheduled)
        self.solution = np.full((self.jobs, self.machines), -1, dtype=int)

        # Per-machine availability countdown (0 = available now)
        self.time_until_available_machine = np.zeros(self.machines, dtype=int)

        # Per-job operation countdown (0 = not running)
        self.time_until_finish_current_op_jobs = np.zeros(self.jobs, dtype=int)

        # Which operation index each job is currently on
        self.todo_time_step_job = np.zeros(self.jobs, dtype=int)

        # Cumulative operation time completed per job
        self.total_perform_op_time_jobs = np.zeros(self.jobs, dtype=int)

        # Which machine each job needs next (-1 = job complete)
        self.needed_machine_jobs = np.zeros(self.jobs, dtype=int)

        # Idle time tracking
        self.total_idle_time_jobs = np.zeros(self.jobs, dtype=int)
        self.idle_time_jobs_last_op = np.zeros(self.jobs, dtype=int)

        # illegal_actions[machine][job] = True when job was made illegal via no-op
        self.illegal_actions = np.zeros((self.machines, self.jobs), dtype=bool)

        # action_illegal_no_op[job] = True when this job was blocked by a no-op choice
        self.action_illegal_no_op = np.zeros(self.jobs, dtype=bool)

        # machine_legal[machine] = True when this machine has at least one legal job
        self.machine_legal = np.zeros(self.machines, dtype=bool)

        # Populate needed_machine_jobs and machine_legal from op 0 of each job
        for job in range(self.jobs):
            needed_machine = self.instance_matrix[job][0][0]
            self.needed_machine_jobs[job] = needed_machine
            if not self.machine_legal[needed_machine]:
                self.machine_legal[needed_machine] = True
                self.nb_machine_legal += 1

        # state matrix: shape (jobs, 7) — normalized features for each job
        self.obs_state = np.zeros((self.jobs, 7), dtype=float)

        # Timestamp anchor for Gantt chart rendering
        self.start_timestamp = datetime.datetime.now().timestamp()

        # Episode completion bookkeeping
        self.last_time_step = float("inf")
        self.last_solution = None

    # ==================================================================
    # Observation builder
    # ==================================================================

    def _build_observation(self) -> dict:
        """
        Sync col-0 of obs_state with legal_actions and return raw obs dict.

        Returns:
            dict with keys:
                'real_obs'    : np.ndarray shape (jobs, 7)
                'action_mask' : np.ndarray shape (jobs + 1,) bool
        """
        self.obs_state[:, 0] = self.legal_actions[:-1]
        return {
            "real_obs": self.obs_state,
            "action_mask": self.legal_actions,
        }

    def _raw_obs_to_jss_observation(
        self,
        raw_obs: dict,
        reward: float = 0.0,
        done: bool = False,
        metadata: Optional[dict] = None,
    ) -> JssObservation:
        """
        Convert raw obs dict → JssObservation (the openenv return type).

        Args:
            raw_obs  : dict from _build_observation()
            reward   : scaled reward for this step
            done     : whether the episode just ended
            metadata : optional extra info dict

        Returns:
            JssObservation ready to return to the caller
        """
        action_mask: list = raw_obs["action_mask"].tolist()
        real_obs: list = raw_obs["real_obs"].tolist()

        makespan = (
            float(self.last_time_step)
            if done and self.last_time_step != float("inf")
            else None
        )

        base_meta = {
            "step": self._state.step_count,
            "cumulative_reward": round(self._cumulative_reward, 4),
        }
        if metadata:
            base_meta.update(metadata)

        return JssObservation(
            action_mask=action_mask,
            real_obs=real_obs,
            current_time_step=int(self.current_time_step),
            num_legal_actions=int(self.nb_legal_actions),
            num_legal_machines=int(self.nb_machine_legal),
            makespan_so_far=makespan,
            done=done,
            reward=float(reward),
            metadata=base_meta,
        )

    # ==================================================================
    # Core scheduling logic — increase_time_step
    # ==================================================================

    def _increase_time_step(self) -> int:
        """
        Pop the next event from the queue, advance current_time_step,
        and update all job/machine state variables accordingly.

        This is the heartbeat of the scheduler. It is called whenever
        no machine is currently free to accept a new job.

        Returns:
            hole_planning: total machine idle time accumulated in this advance
                           (used as a negative contribution to reward)
        """
        hole_planning = 0

        # Pop the next scheduled event
        next_time = self.next_time_step.pop(0)
        self.next_jobs.pop(0)

        difference = next_time - self.current_time_step
        self.current_time_step = next_time

        # ── update every job ──────────────────────────────────────────
        for job in range(self.jobs):
            was_left_time = self.time_until_finish_current_op_jobs[job]

            if was_left_time > 0:
                # Job is currently running on a machine
                performed = min(difference, was_left_time)
                self.time_until_finish_current_op_jobs[job] = max(
                    0, was_left_time - difference
                )
                self.obs_state[job][1] = (
                    self.time_until_finish_current_op_jobs[job] / self.max_time_op
                )

                self.total_perform_op_time_jobs[job] += performed
                self.obs_state[job][3] = (
                    self.total_perform_op_time_jobs[job] / self.max_time_jobs
                )

                # Operation just finished
                if self.time_until_finish_current_op_jobs[job] == 0:
                    self.total_idle_time_jobs[job] += difference - was_left_time
                    self.obs_state[job][6] = (
                        self.total_idle_time_jobs[job] / self.sum_op
                    )
                    self.idle_time_jobs_last_op[job] = difference - was_left_time
                    self.obs_state[job][5] = (
                        self.idle_time_jobs_last_op[job] / self.sum_op
                    )

                    # Advance to next operation
                    self.todo_time_step_job[job] += 1
                    self.obs_state[job][2] = (
                        self.todo_time_step_job[job] / self.machines
                    )

                    if self.todo_time_step_job[job] < self.machines:
                        # More operations remain — update which machine is needed next
                        self.needed_machine_jobs[job] = self.instance_matrix[job][
                            self.todo_time_step_job[job]
                        ][0]
                        self.obs_state[job][4] = (
                            max(
                                0,
                                self.time_until_available_machine[
                                    self.needed_machine_jobs[job]
                                ]
                                - difference,
                            )
                            / self.max_time_op
                        )
                    else:
                        # Job fully complete
                        self.needed_machine_jobs[job] = -1
                        self.obs_state[job][4] = 1.0
                        if self.legal_actions[job]:
                            self.legal_actions[job] = False
                            self.nb_legal_actions -= 1

            elif self.todo_time_step_job[job] < self.machines:
                # Job is idle/waiting — accumulate idle time
                self.total_idle_time_jobs[job] += difference
                self.idle_time_jobs_last_op[job] += difference
                self.obs_state[job][5] = (
                    self.idle_time_jobs_last_op[job] / self.sum_op
                )
                self.obs_state[job][6] = (
                    self.total_idle_time_jobs[job] / self.sum_op
                )

        # ── update every machine ───────────────────────────────────────
        for machine in range(self.machines):
            if self.time_until_available_machine[machine] < difference:
                # Machine was idle for part of this time window → schedule hole
                hole_planning += difference - self.time_until_available_machine[machine]

            self.time_until_available_machine[machine] = max(
                0, self.time_until_available_machine[machine] - difference
            )

            if self.time_until_available_machine[machine] == 0:
                # Machine is now free — make waiting jobs legal again
                for job in range(self.jobs):
                    if (
                        self.needed_machine_jobs[job] == machine
                        and not self.legal_actions[job]
                        and not self.illegal_actions[machine][job]
                    ):
                        self.legal_actions[job] = True
                        self.nb_legal_actions += 1
                        if not self.machine_legal[machine]:
                            self.machine_legal[machine] = True
                            self.nb_machine_legal += 1

        return hole_planning

    # ==================================================================
    # Heuristic — prioritize non-final operations
    # ==================================================================

    def _prioritization_non_final(self) -> None:
        """
        Heuristic: when a machine has both final and non-final operations competing,
        suppress final operations that take longer than the fastest non-final one.

        Rationale: scheduling a non-final operation first unlocks the next operation
        sooner, improving machine utilization and reducing overall makespan.
        """
        if self.nb_machine_legal < 1:
            return

        for machine in range(self.machines):
            if not self.machine_legal[machine]:
                continue

            final_jobs = []
            non_final_jobs = []
            min_non_final_time = float("inf")

            for job in range(self.jobs):
                if (
                    self.needed_machine_jobs[job] == machine
                    and self.legal_actions[job]
                ):
                    op_idx = self.todo_time_step_job[job]
                    if op_idx == self.machines - 1:
                        # This is the job's last operation
                        final_jobs.append(job)
                    else:
                        # Non-final: check if its NEXT machine is already free
                        duration = self.instance_matrix[job][op_idx][1]
                        next_machine = self.instance_matrix[job][op_idx + 1][0]
                        if self.time_until_available_machine[next_machine] == 0:
                            min_non_final_time = min(min_non_final_time, duration)
                            non_final_jobs.append(job)

            # Suppress slow final operations when faster non-final ops exist
            if non_final_jobs:
                for job in final_jobs:
                    op_idx = self.todo_time_step_job[job]
                    duration = self.instance_matrix[job][op_idx][1]
                    if duration > min_non_final_time:
                        self.legal_actions[job] = False
                        self.nb_legal_actions -= 1

    # ==================================================================
    # Heuristic — check whether no-op (wait) is beneficial
    # ==================================================================

    def _check_no_op(self) -> None:
        """
        Decide whether the no-op (wait) action should be legal.

        Waiting is made legal only when ALL currently legal machines would be
        better utilized by a future job that is not yet schedulable.

        This prevents greedily filling machines with jobs that would block
        more critical operations arriving shortly.
        """
        # Default: waiting is not allowed
        self.legal_actions[self.jobs] = False

        # Only evaluate when:
        #   - there are future events to wait for
        #   - few enough legal machines/actions (keep compute cheap)
        if not (
            len(self.next_time_step) > 0
            and self.nb_machine_legal <= 3
            and self.nb_legal_actions <= 4
        ):
            return

        machine_next = set()
        next_event_time = self.next_time_step[0]
        max_horizon = self.current_time_step
        max_horizon_machine = [
            self.current_time_step + self.max_time_op
            for _ in range(self.machines)
        ]

        # Pass 1: inspect currently legal jobs
        for job in range(self.jobs):
            if not self.legal_actions[job]:
                continue
            op_idx = self.todo_time_step_job[job]
            machine_needed = self.instance_matrix[job][op_idx][0]
            duration = self.instance_matrix[job][op_idx][1]
            end_time = self.current_time_step + duration

            # If this job finishes before the next event it's better to schedule now
            if end_time < next_event_time:
                return

            max_horizon_machine[machine_needed] = min(
                max_horizon_machine[machine_needed], end_time
            )
            max_horizon = max(max_horizon, max_horizon_machine[machine_needed])

        # Pass 2: inspect currently illegal jobs (future candidates)
        for job in range(self.jobs):
            if self.legal_actions[job]:
                continue

            # Case A: job is currently running and has subsequent operations
            if (
                self.time_until_finish_current_op_jobs[job] > 0
                and self.todo_time_step_job[job] + 1 < self.machines
            ):
                op_idx = self.todo_time_step_job[job] + 1
                time_needed = (
                    self.current_time_step
                    + self.time_until_finish_current_op_jobs[job]
                )
                while op_idx < self.machines - 1 and max_horizon > time_needed:
                    m = self.instance_matrix[job][op_idx][0]
                    if (
                        max_horizon_machine[m] > time_needed
                        and self.machine_legal[m]
                    ):
                        machine_next.add(m)
                        if len(machine_next) == self.nb_machine_legal:
                            self.legal_actions[self.jobs] = True
                            return
                    time_needed += self.instance_matrix[job][op_idx][1]
                    op_idx += 1

            # Case B: job is waiting for its machine to become free
            elif (
                not self.action_illegal_no_op[job]
                and self.todo_time_step_job[job] < self.machines
            ):
                op_idx = self.todo_time_step_job[job]
                m = self.instance_matrix[job][op_idx][0]
                time_needed = (
                    self.current_time_step
                    + self.time_until_available_machine[m]
                )
                while op_idx < self.machines - 1 and max_horizon > time_needed:
                    m = self.instance_matrix[job][op_idx][0]
                    if (
                        max_horizon_machine[m] > time_needed
                        and self.machine_legal[m]
                    ):
                        machine_next.add(m)
                        if len(machine_next) == self.nb_machine_legal:
                            self.legal_actions[self.jobs] = True
                            return
                    time_needed += self.instance_matrix[job][op_idx][1]
                    op_idx += 1

    # ==================================================================
    # Done check
    # ==================================================================

    def _is_done(self) -> bool:
        """
        Episode ends when there are no remaining legal actions,
        meaning every job has been fully scheduled.
        """
        if self.nb_legal_actions == 0:
            self.last_time_step = self.current_time_step
            self.last_solution = self.solution.copy()
            return True
        return False

    # ==================================================================
    # Reward scaler
    # ==================================================================

    def _reward_scaler(self, reward: float) -> float:
        """Normalize reward by max single-operation time."""
        return reward / self.max_time_op

    # ==================================================================
    # openenv interface — reset
    # ==================================================================

    def reset(self) -> JssObservation:
        """
        Reset the environment to a fresh initial state.

        All jobs start as legal. No-op starts as illegal.
        Time step is 0. No operations have been scheduled.

        Returns:
            JssObservation representing the initial state.
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._done = False
        self._cumulative_reward = 0.0
        self._reset_count += 1

        self._init_episode_vars()

        raw_obs = self._build_observation()
        return self._raw_obs_to_jss_observation(
            raw_obs,
            reward=0.0,
            done=False,
            metadata={"event": "reset", "reset_count": self._reset_count},
        )

    # ==================================================================
    # openenv interface — step
    # ==================================================================

    def step(self, action: JssAction) -> JssObservation:  # type: ignore[override]
        """
        Execute one scheduling decision.

        Args:
            action: JssAction with job_index:
                    - 0 … jobs-1  →  Schedule that job on its next required machine
                    - jobs        →  No-op: skip current legal jobs, advance time

        Returns:
            JssObservation with updated state, reward, and done flag.

        Raises:
            RuntimeError : if called after episode has ended (before reset)
            ValueError   : if job_index is out of range or the chosen action is illegal
        """
        if self._done:
            raise RuntimeError(
                "Episode is already finished. Call reset() to start a new episode."
            )

        job_index = action.job_index

        # ── bounds check ──────────────────────────────────────────────
        if job_index < 0 or job_index > self.jobs:
            raise ValueError(
                f"job_index {job_index} out of range. "
                f"Valid: 0–{self.jobs - 1} (jobs) or {self.jobs} (no-op)."
            )

        # ── legality check ────────────────────────────────────────────
        if not self.legal_actions[job_index]:
            legal_indices = np.where(self.legal_actions)[0].tolist()
            raise ValueError(
                f"Action {job_index} is not legal at time step {self.current_time_step}. "
                f"Legal actions right now: {legal_indices}"
            )

        self._state.step_count += 1
        reward = 0.0

        # ══════════════════════════════════════════════════════════════
        # BRANCH A — No-op: give up current legal actions, advance time
        # ══════════════════════════════════════════════════════════════
        if job_index == self.jobs:
            # Mark all currently legal jobs as blocked (no-op blocked)
            self.nb_machine_legal = 0
            self.nb_legal_actions = 0
            for job in range(self.jobs):
                if self.legal_actions[job]:
                    self.legal_actions[job] = False
                    needed_machine = self.needed_machine_jobs[job]
                    self.machine_legal[needed_machine] = False
                    self.illegal_actions[needed_machine][job] = True
                    self.action_illegal_no_op[job] = True

            # Keep advancing time until at least one machine is free
            while self.nb_machine_legal == 0:
                reward -= self._increase_time_step()

            self._prioritization_non_final()
            self._check_no_op()
            scaled_reward = self._reward_scaler(reward)
            self._cumulative_reward += scaled_reward
            done = self._is_done()
            self._done = done

            return self._raw_obs_to_jss_observation(
                self._build_observation(),
                reward=scaled_reward,
                done=done,
                metadata={"action_taken": "no-op (wait)"},
            )

        # ══════════════════════════════════════════════════════════════
        # BRANCH B — Schedule job `job_index` on its next machine
        # ══════════════════════════════════════════════════════════════
        op_idx = self.todo_time_step_job[job_index]
        machine_needed = self.needed_machine_jobs[job_index]
        duration = self.instance_matrix[job_index][op_idx][1]

        # Positive reward contribution for useful work
        reward += duration

        # Lock the machine for `duration` time units
        self.time_until_available_machine[machine_needed] = duration
        self.time_until_finish_current_op_jobs[job_index] = duration
        self.obs_state[job_index][1] = duration / self.max_time_op

        # Register this event in the future-event queue (sorted)
        finish_time = self.current_time_step + duration
        if finish_time not in self.next_time_step:
            idx = bisect.bisect_left(self.next_time_step, finish_time)
            self.next_time_step.insert(idx, finish_time)
            self.next_jobs.insert(idx, job_index)

        # Record start time in the solution matrix
        self.solution[job_index][op_idx] = self.current_time_step

        # Make all other jobs that need this machine illegal for now
        for job in range(self.jobs):
            if (
                self.needed_machine_jobs[job] == machine_needed
                and self.legal_actions[job]
            ):
                self.legal_actions[job] = False
                self.nb_legal_actions -= 1

        # Mark this machine as unavailable
        self.nb_machine_legal -= 1
        self.machine_legal[machine_needed] = False

        # Lift no-op blocks for jobs on this machine (machine is now scheduled)
        for job in range(self.jobs):
            if self.illegal_actions[machine_needed][job]:
                self.action_illegal_no_op[job] = False
                self.illegal_actions[machine_needed][job] = False

        # If no free machines remain, advance time until one becomes free
        while self.nb_machine_legal == 0 and len(self.next_time_step) > 0:
            reward -= self._increase_time_step()

        self._prioritization_non_final()
        self._check_no_op()

        scaled_reward = self._reward_scaler(reward)
        self._cumulative_reward += scaled_reward
        done = self._is_done()
        self._done = done

        return self._raw_obs_to_jss_observation(
            self._build_observation(),
            reward=scaled_reward,
            done=done,
            metadata={
                "action_taken": f"scheduled job {job_index}",
                "job_index": job_index,
                "machine_used": int(machine_needed),
                "operation_duration": int(duration),
            },
        )

    # ==================================================================
    # openenv interface — state property
    # ==================================================================

    @property
    def state(self) -> State:
        """Current episode state (episode_id + step_count)."""
        return self._state

    # ==================================================================
    # openenv interface — render (Gantt chart)
    # ==================================================================

    def render(self) -> Optional[object]:
        """
        Build a Plotly Gantt chart of the current (partial or complete) schedule.

        Each bar = one operation. Rows = jobs. Colors = machines.

        Returns:
            plotly Figure, or None if nothing has been scheduled yet.
        """
        try:
            import pandas as pd
            import plotly.figure_factory as ff
        except ImportError:
            raise ImportError(
                "render() requires plotly and pandas: "
                "pip install plotly pandas"
            )

        rows = []
        for job in range(self.jobs):
            for op in range(self.machines):
                if self.solution[job][op] == -1:
                    break
                start_sec = self.start_timestamp + self.solution[job][op]
                finish_sec = start_sec + self.instance_matrix[job][op][1]
                rows.append({
                    "Task": f"Job {job}",
                    "Start": datetime.datetime.fromtimestamp(start_sec),
                    "Finish": datetime.datetime.fromtimestamp(finish_sec),
                    "Resource": f"Machine {self.instance_matrix[job][op][0]}",
                })

        if not rows:
            return None

        df = pd.DataFrame(rows)
        fig = ff.create_gantt(
            df,
            index_col="Resource",
            colors=self.colors,
            show_colorbar=True,
            group_tasks=True,
        )
        fig.update_yaxes(autorange="reversed")
        return fig