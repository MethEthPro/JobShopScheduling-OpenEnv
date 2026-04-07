import os
import textwrap
import re
from typing import List, Optional

from openai import OpenAI
# Assuming these are in your models.py or accessible in the path
from models import  JssAction
from server import JssEnvironment

# --- Environment Configuration ---
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
TASK_NAME = os.getenv("JSS_TASK", "schedule-ta80")
BENCHMARK = os.getenv("JSS_BENCHMARK", "job-shop-scheduling")
MAX_STEPS = 8  
TEMPERATURE = 0.7
MAX_TOKENS = 150
SUCCESS_SCORE_THRESHOLD = 0.1


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an expert scheduler for Job Shop Scheduling (JSS) problems.
 
    At each step you receive:
    - current_time_step : the simulation clock
    - num_legal_actions : how many jobs can be scheduled right now
    - action_mask       : list of booleans (index = job_index; last entry = no-op)
    - real_obs          : one row per job, 7 normalized features [0, 1]:
        col 0  is_legal          — 1.0 if job can be scheduled now
        col 1  time_left_current — remaining op time / max_time_op
        col 2  op_progress       — current op index / total machines
        col 3  total_work_done   — cumulative completed op time / max_time_jobs
        col 4  machine_wait      — time until needed machine is free / max_time_op
        col 5  idle_last_op      — idle time since last op / sum_op
        col 6  total_idle        — cumulative idle time / sum_op
 
    Your goal is to MINIMISE makespan (total completion time).
    Strategy: prefer legal jobs whose needed machine will be free soonest
    (low col 4), then jobs that are furthest through their operations (high col 2),
    and avoid the no-op unless no better option exists.
 
    Reply with EXACTLY ONE integer — the job_index to schedule.
    No explanation, no punctuation, just the integer.
    """
).strip()

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: int, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action (JOB INDEX CHOSEN) = {action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

def build_user_prompt(obs) -> str:
    # Format the legal actions for the prompt
    legal_indices = [i for i, is_legal in enumerate(obs.action_mask) if is_legal]
    
    prompt = f"Current Time: {obs.current_time_step}\n"
    prompt += f"Legal Job Indices: {legal_indices}\n"
    prompt += "Job Status (Normalized: Progress, Work Done, Machine Wait):\n"
    
    # We only show a summary of the real_obs to save tokens
    for i in legal_indices:
        if i < len(obs.real_obs):
            row = obs.real_obs[i]
            # row[2]: progress, row[3]: total_work_done, row[4]: machine_wait
            prompt += f"- Job {i}: Progress {row[2]:.2f}, Done {row[3]:.2f}, Wait {row[4]:.2f}\n"
    
    prompt += "\nPick the best Job Index to schedule next:"
    return prompt

def get_model_action(client: OpenAI, obs) -> int:
    user_prompt = build_user_prompt(obs)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        text = (completion.choices[0].message.content or "").strip()
        # Extract the first integer found in the response
        match = re.search(r'\d+', text)
        if match:
            return int(match.group())
        return [i for i, m in enumerate(obs.action_mask) if m][0] # Fallback to first legal
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return [i for i, m in enumerate(obs.action_mask) if m][0]

def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    
    # Initialize your environment (synchronous as per your jss_environment.py)
    env = JssEnvironment()
    
    rewards: List[float] = []
    steps_taken = 0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset()
        
        for step in range(1, MAX_STEPS + 1):
            if obs.done:
                break

            action_idx = get_model_action(client, obs)
            
            try:
                # Execution
                action = JssAction(job_index=action_idx)
                obs = env.step(action)
                
                reward = obs.reward
                done = obs.done
                
                rewards.append(reward)
                steps_taken = step
                log_step(step=step, action=action_idx, reward=reward, done=done, error=None)
                
                if done:
                    success = True
                    break
            except Exception as e:
                log_step(step=step, action=action_idx, reward=0.0, done=False, error=str(e))
                break

        # For JSS, score is often normalized based on total cumulative reward 
        # or proximity to a known lower bound. Here we use a simple normalization.
        total_reward = sum(rewards)
        score = min(max(total_reward / 100.0, 0.0), 1.0) # Example normalization

    finally:
        # env doesn't have a close() in your code, but good practice if it did
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    main()