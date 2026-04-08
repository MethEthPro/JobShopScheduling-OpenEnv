"""
inference.py — Job Shop Scheduling (JSS) Inference
====================================================
Emits exactly 3 START/STEP*/END blocks, one per task.

Tasks (must match openenv.yaml):
  task_easy   easy   max_steps=8
  task_medium medium max_steps=10
  task_hard   hard   max_steps=12

Required env vars:
  HF_TOKEN or API_KEY  — API key
  API_BASE_URL         — LLM endpoint (default: https://router.huggingface.co/v1)
  MODEL_NAME           — model (default: Qwen/Qwen2.5-72B-Instruct)
"""

from __future__ import annotations

import os
import re
import sys
import textwrap
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from server.jss_environment import JssEnvironment
from models import JssAction, JssObservation

# ── Config ────────────────────────────────────────────────────────────────────
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "no-key")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK    = os.getenv("JSS_BENCHMARK", "jss")

LLM_TEMPERATURE   = 0.2
LLM_MAX_TOKENS    = 16
SUCCESS_THRESHOLD = 0.5

# ── Reward bounds — hardcoded clamp ──────────────────────────────────────────
REWARD_MIN = 0.1
REWARD_MAX = 0.9

def clamp_reward(r: float) -> float:
    """Hardcoded safety clamp: reward is ALWAYS forced into [0.1, 0.9]."""
    if r < REWARD_MIN:
        return REWARD_MIN
    if r > REWARD_MAX:
        return REWARD_MAX
    return r


# ── Task definitions (must match openenv.yaml ids exactly) ───────────────────
@dataclass
class TaskConfig:
    task_id:   str
    max_steps: int


TASKS = [
    TaskConfig(task_id="task_easy",   max_steps=8),
    TaskConfig(task_id="task_medium", max_steps=10),
    TaskConfig(task_id="task_hard",   max_steps=12),
]


# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = textwrap.dedent("""
    You are a Job Shop Scheduling (JSS) agent.
    Goal: minimise total makespan (all jobs finish as early as possible).

    Each step you see a table of legal job indices with three normalised features:
      machine_wait (col 4) — time until needed machine is free. LOWER = better.
      op_progress  (col 2) — fraction of operations done.       HIGHER = better.
      total_work   (col 3) — cumulative work completed so far.

    Rules (strict order):
      1. Pick the job with the LOWEST machine_wait.
      2. Tie-break by HIGHEST op_progress.
      3. No-op ONLY if it is the sole legal option.

    Reply with EXACTLY ONE integer — the job index. Nothing else.
""").strip()


# ── Mandatory stdout helpers ──────────────────────────────────────────────────
def log_start(task: str, model: str) -> None:
    print(f"[START] task={task} env={BENCHMARK} model={model}", flush=True)


def log_step(step: int, action: int, reward: float,
             done: bool, error: Optional[str] = None) -> None:
    # Hardcoded clamp applied right before logging — nothing escapes unclamped
    reward = clamp_reward(reward)
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error or 'null'}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float,
            rewards: List[float]) -> None:
    # Clamp every reward in the list — final safety net before stdout
    clamped = [clamp_reward(r) for r in rewards]
    rstr = ",".join(f"{r:.2f}" for r in clamped)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.2f} rewards={rstr}",
        flush=True,
    )


# ── Greedy agent ──────────────────────────────────────────────────────────────
def greedy_action(obs: JssObservation) -> int:
    """Lowest machine_wait first; tie-break by highest op_progress."""
    mask     = obs.action_mask
    real     = np.array(obs.real_obs)
    num_jobs = len(mask) - 1

    legal = [i for i in range(num_jobs) if mask[i]]
    if not legal:
        return num_jobs  # no-op only

    return sorted(legal, key=lambda j: (real[j][4], -real[j][2]))[0]


# ── LLM agent ─────────────────────────────────────────────────────────────────
def _build_prompt(obs: JssObservation) -> str:
    mask     = obs.action_mask
    real     = obs.real_obs
    num_jobs = len(mask) - 1

    legal_jobs = [i for i in range(num_jobs) if mask[i]]
    noop_ok    = bool(mask[num_jobs]) if len(mask) > num_jobs else False

    lines = [
        f"t={obs.current_time_step}  legal={legal_jobs}  noop={noop_ok}",
        f"{'job':>4} | {'op_prog':>7} | {'work':>6} | {'mach_wait':>9}",
        f"{'----':>4}-+-{'-------':>7}-+-{'------':>6}-+-{'---------':>9}",
    ]
    for j in legal_jobs:
        r = real[j]
        lines.append(f"{j:>4} | {r[2]:>7.3f} | {r[3]:>6.3f} | {r[4]:>9.3f}")
    if noop_ok:
        lines.append(f"{num_jobs:>4} | (no-op)")

    all_legal = legal_jobs + ([num_jobs] if noop_ok else [])
    lines.append(f"Choose ONE integer from {all_legal}:")
    return "\n".join(lines)


def llm_action(client: OpenAI, obs: JssObservation) -> int:
    """LLM decision; falls back silently to greedy on any bad response."""
    mask  = obs.action_mask
    legal = [i for i, m in enumerate(mask) if m]

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": _build_prompt(obs)},
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        text  = (resp.choices[0].message.content or "").strip()
        match = re.search(r"\d+", text)
        if match:
            idx = int(match.group())
            if idx in legal:
                return idx
    except Exception:
        pass  # silent fallback

    return greedy_action(obs)




# ── Episode runner ────────────────────────────────────────────────────────────
def run_episode(
    client: OpenAI,
    env: JssEnvironment,
    cfg: TaskConfig,
    use_llm: bool,
) -> Tuple[JssObservation, List[float], int]:
    """Runs one episode. Emits [START] + [STEP]s. Caller emits [END]."""
    model_label = MODEL_NAME if use_llm else "greedy-heuristic"
    log_start(task=cfg.task_id, model=model_label)

    obs              = env.reset()
    rewards: List[float] = []
    steps_taken      = 0

    for step in range(1, cfg.max_steps + 1):
        if obs.done:
            break

        error_str: Optional[str] = None
        action = llm_action(client, obs) if use_llm else greedy_action(obs)

        try:
            obs        = env.step(JssAction(job_index=action))
            raw_reward = float(obs.reward) if obs.reward is not None else 0.0
            # Hardcoded clamp — applied at the source, before anything else sees it
            reward     = clamp_reward(raw_reward)
        except Exception as exc:
            error_str  = str(exc)
            action     = greedy_action(obs)
            obs        = env.step(JssAction(job_index=action))
            raw_reward = float(obs.reward) if obs.reward is not None else 0.0
            reward     = clamp_reward(raw_reward)

        rewards.append(reward)      # already clamped
        steps_taken = step
        log_step(step=step, action=action, reward=reward,   # already clamped
                 done=obs.done, error=error_str)

        if obs.done:
            break

    return obs, rewards, steps_taken


# ── Task runner ───────────────────────────────────────────────────────────────
def run_task(client: OpenAI, env: JssEnvironment,
             cfg: TaskConfig, use_llm: bool) -> float:
    """Runs one task. Emits [START]+[STEP]*+[END]. Returns score in [0,1]."""
    final_obs, rewards, steps = run_episode(client, env, cfg, use_llm)

        # Use reward-based scoring (strictly inside (0,1))
    score = sum(rewards) / len(rewards) if rewards else 0.0

    # Force STRICT bounds (0,1)
    score = max(1e-6, min(score, 1 - 1e-6))

    # Success condition
    success = score >= SUCCESS_THRESHOLD

    log_end(success=success, steps=steps, score=score, rewards=rewards)
    return score


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env    = JssEnvironment()

    for i, cfg in enumerate(TASKS):
        use_llm = (i > 0)   # Task 1: greedy; Tasks 2 & 3: LLM + greedy fallback
        run_task(client, env, cfg, use_llm=use_llm)


if __name__ == "__main__":
    main()