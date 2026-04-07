# tasks.py
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""
JSS Environment — Agent Graded Tasks
=====================================

Three tasks of increasing difficulty. Each task:
  - Defines a concrete objective
  - Provides a programmatic grader that returns a score in [0.0, 1.0]
  - Has clear, deterministic success/failure criteria

Task 1 (Easy)   — Complete the episode: schedule every job to completion.
Task 2 (Medium) — Achieve a makespan at or below a fixed threshold.
Task 3 (Hard)   — Beat the greedy baseline makespan.

Usage (local, no server):
    python tasks.py

Usage (against live server):
    # Terminal 1: uv run server
    # Terminal 2: python tasks.py --server
"""

import argparse
import sys
import os
import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Import — works both locally and against the server
# ---------------------------------------------------------------------------

try:
    from server.jss_environment import JssEnvironment
    from models import JssAction, JssObservation
    USE_LOCAL = True
except ImportError:
    from server.jss_environment import JssEnvironment
    from models import JssAction, JssObservation
    USE_LOCAL = True


# ===========================================================================
# Agent type alias
# Agent = callable that receives JssObservation and returns JssAction
# ===========================================================================

Agent = Callable[[JssObservation], JssAction]


# ===========================================================================
# Shared helpers
# ===========================================================================

def run_episode_local(agent: Agent, env: JssEnvironment) -> JssObservation:
    """
    Run one full episode using a local JssEnvironment (no server needed).

    Args:
        agent : callable (obs -> action)
        env   : JssEnvironment instance (already instantiated)

    Returns:
        Final JssObservation with done=True
    """
    obs = env.reset()
    while not obs.done:
        action = agent(obs)
        obs = env.step(action)
    return obs


def run_episode_server(agent: Agent, sync_client) -> JssObservation:
    """
    Run one full episode using a live server via sync WebSocket client.

    Args:
        agent       : callable (obs -> action)
        sync_client : connected sync client from JssEnv.sync()

    Returns:
        Final JssObservation with done=True
    """
    result = sync_client.reset()
    obs = result.observation
    while not obs.done:
        action = agent(obs)
        result = sync_client.step(action)
        obs = result.observation
    return obs


# ---------------------------------------------------------------------------
# Built-in reference agents
# ---------------------------------------------------------------------------

def random_agent(obs: JssObservation) -> JssAction:
    """Pick uniformly at random from all legal actions."""
    mask = np.array(obs.action_mask, dtype=float)
    legal = np.where(mask)[0]
    return JssAction(job_index=int(np.random.choice(legal)))


def greedy_agent(obs: JssObservation) -> JssAction:
    """
    Schedule the legal job with the LEAST total work done so far (col 3).
    Falls back to no-op if that is the only legal action.
    """
    mask = np.array(obs.action_mask, dtype=bool)
    real_obs = np.array(obs.real_obs)
    num_jobs = len(mask) - 1
    legal_jobs = [i for i in range(num_jobs) if mask[i]]
    if not legal_jobs:
        return JssAction(job_index=num_jobs)   # no-op
    work_done = [real_obs[j][3] for j in legal_jobs]
    return JssAction(job_index=legal_jobs[int(np.argmin(work_done))])


def noop_first_agent(obs: JssObservation) -> JssAction:
    """
    Always prefer the no-op action if it is legal, else pick randomly.
    Useful for stress-testing Task 1 — a bad agent that stalls.
    """
    if obs.action_mask[-1]:
        return JssAction(job_index=len(obs.action_mask) - 1)
    return random_agent(obs)


# ===========================================================================
# Task result dataclass
# ===========================================================================

@dataclass
class TaskResult:
    task_name: str
    score: float                    # [0.0, 1.0]
    passed: bool                    # score >= pass_threshold
    makespan: Optional[float]
    details: dict

    def __str__(self) -> str:
        bar = "✅" if self.passed else "❌"
        lines = [
            f"\n{'─'*60}",
            f"  {bar}  {self.task_name}",
            f"{'─'*60}",
            f"  Score    : {self.score:.4f}",
            f"  Passed   : {self.passed}",
            f"  Makespan : {self.makespan}",
        ]
        for k, v in self.details.items():
            lines.append(f"  {k:<20}: {v}")
        return "\n".join(lines)


# ===========================================================================
# TASK 1 — Easy: Complete the episode
# ===========================================================================
#
# Objective:
#   Schedule every job to completion (reach obs.done == True).
#
# Grader:
#   score = 1.0   if obs.done is True  (all jobs scheduled)
#   score = 0.0   otherwise            (episode did not finish)
#
# Pass threshold: score >= 1.0
#
# Why easy: any agent that always picks a legal action will complete the
# episode. The environment auto-advances time, so it is impossible to get
# stuck as long as you never pick an illegal action.
# ===========================================================================

TASK1_PASS_THRESHOLD = 1.0


def grade_task1(final_obs: JssObservation) -> TaskResult:
    """
    Grade Task 1: did the agent complete the episode?

    Args:
        final_obs: observation returned after the last step

    Returns:
        TaskResult with score 1.0 (done) or 0.0 (not done)
    """
    done = final_obs.done
    score = 1.0 if done else 0.0

    return TaskResult(
        task_name="Task 1 (Easy) — Complete the episode",
        score=score,
        passed=score >= TASK1_PASS_THRESHOLD,
        makespan=final_obs.makespan_so_far,
        details={
            "done": done,
            "criterion": "obs.done must be True",
        },
    )


def run_task1(agent: Agent, env_or_client) -> TaskResult:
    """Run Task 1 and return a graded TaskResult."""
    if isinstance(env_or_client, JssEnvironment):
        final_obs = run_episode_local(agent, env_or_client)
    else:
        final_obs = run_episode_server(agent, env_or_client)
    return grade_task1(final_obs)


# ===========================================================================
# TASK 2 — Medium: Achieve makespan ≤ threshold
# ===========================================================================
#
# Objective:
#   Complete the episode AND achieve a makespan at or below TASK2_THRESHOLD.
#
# Threshold calibration:
#   The ta80 instance optimal makespan is ~5183 (from literature).
#   A pure random agent typically achieves ~7000–9000.
#   We set the threshold at 6500 — achievable with a decent heuristic
#   but not trivially by random.
#
# Grader (deterministic, no randomness):
#   - If not done              → score = 0.0
#   - If makespan <= threshold → score = 1.0
#   - Otherwise                → score = max(0, (worst - makespan) /
#                                              (worst - threshold))
#     where worst = TASK2_WORST_MAKESPAN (upper bound for normalization)
#
# Pass threshold: score >= 0.5
# ===========================================================================

TASK2_THRESHOLD     = 6500      # target makespan to beat
TASK2_WORST_MAKESPAN = 10000    # normalization upper bound (very bad schedule)
TASK2_PASS_THRESHOLD = 0.5


def grade_task2(final_obs: JssObservation) -> TaskResult:
    """
    Grade Task 2: did the agent complete the episode with makespan ≤ threshold?

    Score formula:
        0.0                                          if not done
        1.0                                          if makespan <= threshold
        (worst - makespan) / (worst - threshold)     otherwise (clamped to [0,1])

    Args:
        final_obs: observation returned after the last step

    Returns:
        TaskResult with score in [0.0, 1.0]
    """
    if not final_obs.done:
        return TaskResult(
            task_name="Task 2 (Medium) — Makespan ≤ threshold",
            score=0.0,
            passed=False,
            makespan=None,
            details={
                "done": False,
                "threshold": TASK2_THRESHOLD,
                "criterion": f"episode must finish AND makespan ≤ {TASK2_THRESHOLD}",
            },
        )

    makespan = final_obs.makespan_so_far

    if makespan <= TASK2_THRESHOLD:
        score = 1.0
    else:
        # Linear interpolation between worst and threshold
        score = (TASK2_WORST_MAKESPAN - makespan) / (
            TASK2_WORST_MAKESPAN - TASK2_THRESHOLD
        )
        score = float(np.clip(score, 0.0, 1.0))

    return TaskResult(
        task_name="Task 2 (Medium) — Makespan ≤ threshold",
        score=score,
        passed=score >= TASK2_PASS_THRESHOLD,
        makespan=makespan,
        details={
            "makespan":  makespan,
            "threshold": TASK2_THRESHOLD,
            "worst":     TASK2_WORST_MAKESPAN,
            "criterion": f"makespan ≤ {TASK2_THRESHOLD} → score 1.0; "
                         f"linear decay to 0.0 at {TASK2_WORST_MAKESPAN}",
        },
    )


def run_task2(agent: Agent, env_or_client) -> TaskResult:
    """Run Task 2 and return a graded TaskResult."""
    if isinstance(env_or_client, JssEnvironment):
        final_obs = run_episode_local(agent, env_or_client)
    else:
        final_obs = run_episode_server(agent, env_or_client)
    return grade_task2(final_obs)


# ===========================================================================
# TASK 3 — Hard: Beat the greedy baseline
# ===========================================================================
#
# Objective:
#   Achieve a strictly lower makespan than the greedy agent on the SAME
#   environment instance (same reset seed).
#
# Grader (fully deterministic — greedy baseline is recomputed fresh):
#   Step 1: run greedy_agent on a fresh reset  → baseline_makespan
#   Step 2: run the candidate agent on another fresh reset → agent_makespan
#   Step 3:
#     - If agent did not finish              → score = 0.0
#     - If agent_makespan < baseline         → score = 1.0  (strict improvement)
#     - If agent_makespan == baseline        → score = 0.5  (matched baseline)
#     - If agent_makespan > baseline         → score = max(0,
#                                               1 - (agent - baseline) / baseline)
#
# Pass threshold: score >= 1.0  (must strictly beat greedy)
#
# Why hard: the greedy heuristic already performs reasonably well.
# Beating it requires the agent to learn non-greedy scheduling strategies.
# ===========================================================================

TASK3_PASS_THRESHOLD = 1.0


def grade_task3(
    agent_makespan: Optional[float],
    baseline_makespan: float,
    agent_done: bool,
) -> TaskResult:
    """
    Grade Task 3: did the agent beat the greedy baseline?

    Args:
        agent_makespan    : makespan achieved by the agent (None if not done)
        baseline_makespan : makespan achieved by greedy_agent on the same instance
        agent_done        : whether the agent completed the episode

    Returns:
        TaskResult with score in [0.0, 1.0]
    """
    if not agent_done or agent_makespan is None:
        return TaskResult(
            task_name="Task 3 (Hard) — Beat greedy baseline",
            score=0.0,
            passed=False,
            makespan=None,
            details={
                "done":               False,
                "baseline_makespan":  baseline_makespan,
                "criterion":          "must finish AND makespan < greedy baseline",
            },
        )

    if agent_makespan < baseline_makespan:
        score = 1.0                         # strict improvement
    elif agent_makespan == baseline_makespan:
        score = 0.5                         # matched — partial credit
    else:
        # Penalise proportionally to how much worse the agent is
        gap = agent_makespan - baseline_makespan
        score = float(np.clip(1.0 - gap / baseline_makespan, 0.0, 1.0))

    improvement_pct = (
        (baseline_makespan - agent_makespan) / baseline_makespan * 100
    )

    return TaskResult(
        task_name="Task 3 (Hard) — Beat greedy baseline",
        score=score,
        passed=score >= TASK3_PASS_THRESHOLD,
        makespan=agent_makespan,
        details={
            "agent_makespan":    agent_makespan,
            "baseline_makespan": baseline_makespan,
            "improvement_%":     f"{improvement_pct:+.2f}%",
            "criterion":         "agent_makespan < greedy_makespan → score 1.0",
        },
    )


def run_task3(agent: Agent, env_or_client) -> TaskResult:
    """
    Run Task 3: compute greedy baseline then run agent, both on fresh resets.

    Args:
        agent         : candidate agent to evaluate
        env_or_client : local JssEnvironment or live sync_client

    Returns:
        TaskResult with score in [0.0, 1.0]
    """
    is_local = isinstance(env_or_client, JssEnvironment)

    # ── Step 1: compute greedy baseline ───────────────────────────────
    if is_local:
        baseline_obs = run_episode_local(greedy_agent, env_or_client)
    else:
        baseline_obs = run_episode_server(greedy_agent, env_or_client)
    baseline_makespan = baseline_obs.makespan_so_far
    print(f"  [Task 3] Greedy baseline makespan: {baseline_makespan}")

    # ── Step 2: run candidate agent ────────────────────────────────────
    if is_local:
        agent_obs = run_episode_local(agent, env_or_client)
    else:
        agent_obs = run_episode_server(agent, env_or_client)

    return grade_task3(
        agent_makespan=agent_obs.makespan_so_far,
        baseline_makespan=baseline_makespan,
        agent_done=agent_obs.done,
    )


# ===========================================================================
# Runner — evaluates all three tasks for a given agent
# ===========================================================================

def evaluate_agent(
    agent: Agent,
    agent_name: str,
    env_or_client,
    runs: int = 1,
) -> None:
    """
    Evaluate an agent on all three tasks and print a summary.

    For Tasks 1 and 2, if runs > 1, the score is averaged across runs.
    Task 3 always runs once (baseline is recomputed each call).

    Args:
        agent         : callable (obs -> action)
        agent_name    : display name for the agent
        env_or_client : local JssEnvironment or live sync_client
        runs          : number of independent episodes to average (Tasks 1 & 2)
    """
    print(f"\n{'='*60}")
    print(f"  Evaluating agent: {agent_name}  (runs={runs})")
    print(f"{'='*60}")

    # ── Task 1 ────────────────────────────────────────────────────────
    scores_t1 = []
    for _ in range(runs):
        r = run_task1(agent, env_or_client)
        scores_t1.append(r.score)
    t1 = r   # last result for display
    t1.score = float(np.mean(scores_t1))
    t1.passed = t1.score >= TASK1_PASS_THRESHOLD
    print(t1)

    # ── Task 2 ────────────────────────────────────────────────────────
    scores_t2, makespans_t2 = [], []
    for _ in range(runs):
        r = run_task2(agent, env_or_client)
        scores_t2.append(r.score)
        if r.makespan is not None:
            makespans_t2.append(r.makespan)
    t2 = r
    t2.score = float(np.mean(scores_t2))
    t2.passed = t2.score >= TASK2_PASS_THRESHOLD
    t2.makespan = float(np.mean(makespans_t2)) if makespans_t2 else None
    print(t2)

    # ── Task 3 ────────────────────────────────────────────────────────
    t3 = run_task3(agent, env_or_client)
    print(t3)

    # ── Summary ───────────────────────────────────────────────────────
    total = t1.score + t2.score + t3.score
    print(f"\n{'─'*60}")
    print(f"  Agent      : {agent_name}")
    print(f"  T1 score   : {t1.score:.4f}  {'✅' if t1.passed else '❌'}")
    print(f"  T2 score   : {t2.score:.4f}  {'✅' if t2.passed else '❌'}")
    print(f"  T3 score   : {t3.score:.4f}  {'✅' if t3.passed else '❌'}")
    print(f"  Total      : {total:.4f} / 3.0")
    print(f"{'─'*60}")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    np.random.seed(42)

    parser = argparse.ArgumentParser(description="JSS task grader")
    parser.add_argument(
        "--server",
        action="store_true",
        help="Run against live server at http://localhost:8000 instead of locally",
    )
    parser.add_argument(
        "--runs", type=int, default=3,
        help="Number of episodes to average for Tasks 1 & 2 (default: 3)",
    )
    args = parser.parse_args()

    if args.server:
        # ── Server mode ───────────────────────────────────────────────
        from client import JssEnv
        client = JssEnv(base_url="http://localhost:8000")
        sync_client = client.sync()
        with sync_client:
            evaluate_agent(random_agent,   "Random Agent",   sync_client, runs=args.runs)
            evaluate_agent(greedy_agent,   "Greedy Agent",   sync_client, runs=args.runs)
            evaluate_agent(noop_first_agent, "Noop-First Agent", sync_client, runs=args.runs)
    else:
        # ── Local mode ────────────────────────────────────────────────
        env = JssEnvironment()
        evaluate_agent(random_agent,     "Random Agent",     env, runs=args.runs)
        evaluate_agent(greedy_agent,     "Greedy Agent",     env, runs=args.runs)
        evaluate_agent(noop_first_agent, "Noop-First Agent", env, runs=args.runs)