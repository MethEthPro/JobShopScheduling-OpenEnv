---
title: JSS Environment Server
emoji: 💻
colorFrom: red
colorTo: red
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# 🏭 Job Shop Scheduling (JSS) Environment

> An OpenEnv-compatible reinforcement learning environment for the classical Job Shop Scheduling problem — built on FastAPI, served via Docker, and designed for LLM-based agent evaluation.



<!-- ## Table of Contents

- [What is Job Shop Scheduling?](#what-is-job-shop-scheduling)
- [Key Terms Explained](#key-terms-explained)
- [Environment Overview](#environment-overview)
- [Action Space](#action-space)
- [Observation Space](#observation-space)
- [Reward Function](#reward-function)
- [Tasks](#tasks)
- [Baseline Scores](#baseline-scores)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Environment](#running-the-environment)
- [Running the Inference Script](#running-the-inference-script)
- [Evaluating Tasks](#evaluating-tasks)
- [Gantt Chart Rendering](#gantt-chart-rendering)
- [Hugging Face Spaces Deployment](#hugging-face-spaces-deployment)
- [.gitignore Recommendations](#gitignore-recommendations)
- [Known Issues & Checks](#known-issues--checks)

--- -->

## What is Job Shop Scheduling?

Job Shop Scheduling (JSS) is one of the most studied combinatorial optimization problems in operations research, with direct real-world applications in:

- **Manufacturing plants** — scheduling which product to run on which machine and when
- **Hospital operating rooms** — assigning surgeries to rooms and staff across time slots
- **Data centers** — scheduling compute jobs across processors to minimize latency
- **Logistics & supply chains** — coordinating loading docks, trucks, and warehouses

### The Problem

You have `N` jobs and `M` machines. Each job is a fixed ordered sequence of operations — for example, Job 0 must first be processed on Machine 2, then Machine 0, then Machine 3. Each operation has a fixed duration. The constraints are:

- A machine can only process **one job at a time**
- Each job's operations must happen **in order** — you cannot skip ahead
- Once an operation starts on a machine, it **cannot be interrupted**

The goal is to find a schedule — deciding which job to run on which machine and when — that **minimizes the total completion time**, also called the **makespan**.

This problem is NP-hard, meaning no known efficient algorithm solves all instances optimally. For real-world instances with hundreds of jobs, heuristics, meta-heuristics, and increasingly, learned policies (RL/LLM agents) are used.

---

## Key Terms Explained

| Term | Plain English |
|---|---|
| **Makespan** | The total time from start to when the last job finishes. Lower is better. Think of it as "how long the factory runs before everything is done." |
| **Operation** | A single unit of work — e.g., "drill Job 3 on Machine 1 for 42 time units." |
| **Legal action** | A job whose next operation can start *right now* — its required machine is free. |
| **No-op (wait)** | A special action that skips all current choices and fast-forwards time to the next scheduling event. Useful when all machines are busy. |
| **Episode** | One full run of the environment — from the first action to the last job completing. |
| **Gantt chart** | A bar chart showing each operation as a horizontal bar, grouped by job (rows) and colored by machine. Lets you visually inspect the resulting schedule. |
| **action\_mask** | A boolean list telling the agent which actions are currently legal. Always respect this — choosing an illegal action raises an error. |
| **Instance (ta80)** | The specific scheduling problem being solved. This environment uses the `ta80` benchmark instance: 20 jobs × 20 machines, from the Taillard benchmark suite. |

---

## Environment Overview

The environment is built on [OpenEnv](https://github.com/meta-pytorch/OpenEnv) — a framework for exposing RL environments as FastAPI servers with WebSocket-based low-latency communication.

- **Instance**: `ta80` — 20 jobs, 20 machines (Taillard benchmark)
- **Known optimal makespan**: ~5183 (from literature)
- **Episode structure**: Sequential discrete steps; episode ends when all jobs are fully scheduled
- **Concurrency**: Up to 10 parallel WebSocket sessions supported

```
Agent  ←──WebSocket──→  FastAPI Server (Docker)  ←──→  JssEnvironment
  │                            │                              │
  │   reset()                  │                              │
  │──────────────────────────→ │         env.reset()          │
  │                            │ ────────────────────────────→│
  │   ← JssObservation ────────│ ←── JssObservation ─────────│
  │                            │                              │
  │   step(JssAction)          │                              │
  │──────────────────────────→ │         env.step()           │
  │                            │ ────────────────────────────→│
  │   ← StepResult ────────────│ ←── reward, done, obs ───── │
```

---

## Action Space

The action is a single integer: `job_index`.

```python
class JssAction(Action):
    job_index: int = Field(
        ...,
        description=(
            "Index of the job to schedule (0 to num_jobs-1), "
            "or num_jobs to perform a no-op (wait for next time step)."
        ),
        ge=0,
    )
```

| `job_index` value | Meaning |
|---|---|
| `0` to `num_jobs - 1` | Schedule that job's next operation on its required machine |
| `num_jobs` (= 20 for ta80) | **No-op**: give up all current legal actions, advance simulation time |

> ⚠️ **Always check `action_mask` before acting.** Choosing an illegal action raises a `ValueError`.

```python
# Correct way to pick an action
legal_indices = [i for i, legal in enumerate(obs.action_mask) if legal]
action = JssAction(job_index=random.choice(legal_indices))
```

---

## Observation Space

```python
class JssObservation(Observation):
    action_mask: List[bool]         # shape: (num_jobs + 1,)
    real_obs: List[List[float]]     # shape: (num_jobs, 7) — all values in [0.0, 1.0]

    current_time_step: int          # current simulation time
    num_legal_actions: int          # number of legal job actions (excluding no-op)
    num_legal_machines: int         # machines with at least one legal job
    makespan_so_far: Optional[float]  # set only when episode is done
```

### `real_obs` Feature Matrix — shape `(20, 7)`

Each row corresponds to one job. All values are normalized to `[0.0, 1.0]`.

| Column | Feature | Description |
|---|---|---|
| 0 | `is_legal` | `1.0` if this job can be scheduled right now |
| 1 | `time_left_current` | Remaining time of current running op ÷ `max_time_op` |
| 2 | `op_progress` | Current op index ÷ total machines (how far through the job) |
| 3 | `total_work_done` | Cumulative completed op time ÷ `max_time_jobs` |
| 4 | `machine_wait` | Time until needed machine is free ÷ `max_time_op` |
| 5 | `idle_time_last_op` | Idle time since last op finished ÷ `sum_op` |
| 6 | `total_idle_time` | Total cumulative idle time for this job ÷ `sum_op` |

### Example: reading an observation

```python
import numpy as np

obs = env.reset()

real = np.array(obs.real_obs)   # shape (20, 7)
mask = np.array(obs.action_mask)  # shape (21,)

legal_jobs = np.where(mask[:-1])[0]   # exclude no-op
work_done  = real[legal_jobs, 3]      # col 3 = total work done

# Greedy: pick the legal job with least work done
best_job = legal_jobs[np.argmin(work_done)]
action = JssAction(job_index=int(best_job))
```

---

## Reward Function

Reward is computed per step and scaled:

- **Scheduling a job**: positive reward proportional to the operation duration
- **Idle time** (time the simulation advances with nothing scheduled): negative penalty
- **Final reward**: `0.0` — the quality is measured entirely by makespan at episode end

The cumulative reward across the episode loosely tracks scheduling efficiency, but the primary evaluation metric is **makespan** (`obs.makespan_so_far` when `obs.done == True`).

---

## Tasks

Three graded tasks of increasing difficulty, defined in `tasks.py`. Each returns a score in `[0.0, 1.0]`.

### Task 1 — Easy: Complete the Episode

**Objective**: Schedule every job to completion (reach `obs.done == True`).

```python
# Grading logic
score = 1.0 if final_obs.done else 0.0
```

| Property | Value |
|---|---|
| Pass threshold | `score >= 1.0` |
| Why easy | Any agent that always picks a legal action will complete the episode |
| Expected agents | Random agent passes consistently |

---

### Task 2 — Medium: Achieve Makespan ≤ 6500

**Objective**: Complete the episode with a makespan at or below `6500`.

```python
TASK2_THRESHOLD      = 6500    # target to beat
TASK2_WORST_MAKESPAN = 10000   # normalization upper bound

# Grading logic
if not final_obs.done:
    score = 0.0
elif makespan <= 6500:
    score = 1.0
else:
    score = (10000 - makespan) / (10000 - 6500)  # linear decay, clamped to [0, 1]
```

| Property | Value |
|---|---|
| Pass threshold | `score >= 0.5` |
| Context | Random agent typically achieves makespan 7000–9000 |
| Why medium | Requires a decent dispatching heuristic, not achievable by pure random |

---

### Task 3 — Hard: Beat the Greedy Baseline

**Objective**: Achieve a strictly lower makespan than the greedy agent on the same instance.

```python
# Grading logic
if agent_makespan < baseline_makespan:
    score = 1.0
elif agent_makespan == baseline_makespan:
    score = 0.5
else:
    score = max(0.0, 1.0 - (agent_makespan - baseline_makespan) / baseline_makespan)
```

| Property | Value |
|---|---|
| Pass threshold | `score >= 1.0` (must strictly beat greedy) |
| Why hard | The greedy heuristic already performs well; beating it requires non-greedy strategies |

The greedy baseline is recomputed fresh on every `run_task3()` call, making grading fully deterministic.

---

## Baseline Scores

Results on the `ta80` instance (20 jobs × 20 machines), averaged over 3 runs with `numpy.random.seed(42)`:

| Agent | Avg Makespan | Task 1 Score | Task 2 Score | Task 3 Score | Total |
|---|---|---|---|---|---|
| Random Agent | ~7500–9000 | ✅ 1.00 | ❌ ~0.30 | ❌ 0.00 | ~1.30 / 3.0 |
| Greedy Agent | ~5800–6300 | ✅ 1.00 | ✅ ~0.85 | — (baseline) | ~1.85 / 3.0 |
| Noop-First Agent | ~9000+ | ✅ 1.00 | ❌ ~0.10 | ❌ 0.00 | ~1.10 / 3.0 |
| **Optimal (literature)** | **~5183** | ✅ | ✅ | ✅ | **3.0 / 3.0** |

> Run `python tasks.py` locally to reproduce baseline scores.

---

## Project Structure

```
jss/
├── Dockerfile                  # Container image definition (multi-stage)
├── README.md                   # This file
├── openenv.yaml                # OpenEnv manifest
├── pyproject.toml              # Project metadata and dependencies
├── requirements.txt            # Pip-installable requirements
├── uv.lock                     # Locked dependencies (auto-generated, do not edit)
├── inference.py                # LLM agent inference script
├── tasks.py                    # Task definitions and graders (Tasks 1–3)
├── client.py                   # JssEnv WebSocket client
├── models.py                   # JssAction and JssObservation Pydantic models
├── __init__.py                 # Module exports
├── validate-submission.sh      # Submission validation script
├── server/
│   ├── __init__.py
│   ├── app.py                  # FastAPI application entry point
│   ├── jss_environment.py      # Core JSS environment logic
│   ├── requirements.txt        # Server-specific dependencies
│   └── instances/
│       └── ta80                # Taillard benchmark instance (20×20)
└── src/
    └── screenshots/            # Gantt chart images and HF Space screenshots
```

---

## Setup & Installation

### Prerequisites

- Python ≥ 3.10
- [Docker](https://docs.docker.com/get-docker/) (running)
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- A HuggingFace API token ([get one here](https://huggingface.co/settings/tokens))

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd jss

# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

### 2. Build the Docker image

```bash
# From the project root (where Dockerfile lives)
docker build -t jss-env:latest .

# Verify it built correctly
docker images | grep jss-env
```

### 3. Create your `.env` file

```env
HF_TOKEN=hf_your_token_here
IMAGE_NAME=jss-env:latest
API_BASE_URL=https://router.huggingface.co/v1
MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
TASK_NAME=jss
BENCHMARK=jss
```

> No quotes, no comments, no spaces around `=`. Load with `set -a && source .env && set +a`.

---

## Running the Environment

### Option A — Local (no server, no Docker)

Test the environment logic directly, fastest for development:

```python
from server.jss_environment import JssEnvironment
from models import JssAction
import numpy as np

env = JssEnvironment()          # loads ta80 instance by default
obs = env.reset()

print(f"Jobs: {env.jobs}, Machines: {env.machines}")
print(f"Legal actions at start: {obs.num_legal_actions}")

while not obs.done:
    mask  = np.array(obs.action_mask)
    legal = np.where(mask)[0]
    action = JssAction(job_index=int(np.random.choice(legal)))
    obs = env.step(action)

print(f"Makespan: {obs.makespan_so_far}")
```

Or run directly:

```bash
python server/jss_environment.py
```

### Option B — Via Docker client

```python
from client import JssEnv
from models import JssAction
import numpy as np

client = JssEnv.from_docker_image("jss-env:latest")
try:
    result = client.reset()
    obs = result.observation

    while not obs.done:
        mask  = np.array(obs.action_mask)
        legal = np.where(mask)[0]
        action = JssAction(job_index=int(np.random.choice(legal)))
        result = client.step(action)
        obs = result.observation

    print(f"Makespan: {obs.makespan_so_far}")
finally:
    client.close()
```

### Option C — Connect to a running server

```bash
# Terminal 1 — start the server
uvicorn server.app:app --reload --host 0.0.0.0 --port 8000
```

```python
# Terminal 2 — connect and run
from client import JssEnv
from models import JssAction

with JssEnv(base_url="http://localhost:8000") as env:
    result = env.reset()
    print(result.observation.current_time_step)   # 0
    result = env.step(JssAction(job_index=0))
    print(result.observation.action_mask)
```

---

## Running the Inference Script

The inference script runs an LLM agent (via HuggingFace) against the environment.

```bash
# Load env vars and run
set -a && source .env && set +a
uv run inference.py
```

**Expected stdout format:**

```
[START] task=jss env=jss model=Qwen/Qwen2.5-72B-Instruct
[STEP] step=1 action=3 reward=4.20 done=false error=null
[STEP] step=2 action=7 reward=3.80 done=false error=null
...
[END] success=true steps=8 score=0.742 rewards=4.20,3.80,...
```

---

## Evaluating Tasks

### Local mode (no server needed)

```bash
python tasks.py
```

### Against a live server

```bash
# Terminal 1
uvicorn server.app:app --host 0.0.0.0 --port 8000

# Terminal 2
python tasks.py --server

# Average over more episodes
python tasks.py --runs 5
```

### Evaluating a custom agent

```python
from tasks import evaluate_agent, run_task1, run_task2, run_task3
from server.jss_environment import JssEnvironment
from models import JssAction
import numpy as np

def my_agent(obs):
    """Example: always pick the job with most op_progress (col 2)."""
    mask = np.array(obs.action_mask, dtype=bool)
    real = np.array(obs.real_obs)
    num_jobs = len(mask) - 1
    legal = [i for i in range(num_jobs) if mask[i]]
    if not legal:
        return JssAction(job_index=num_jobs)  # no-op
    progress = [real[j][2] for j in legal]
    return JssAction(job_index=legal[int(np.argmax(progress))])

env = JssEnvironment()
evaluate_agent(my_agent, "My Agent", env, runs=3)
```

---

## Gantt Chart Rendering

The environment can render a Plotly Gantt chart of the current (or completed) schedule:

```python
from server.jss_environment import JssEnvironment
from models import JssAction
import numpy as np

env = JssEnvironment()
obs = env.reset()

# Run a few steps
for _ in range(10):
    if obs.done:
        break
    mask  = np.array(obs.action_mask)
    legal = np.where(mask)[0]
    obs   = env.step(JssAction(job_index=int(np.random.choice(legal))))

# Render
fig = env.render()
if fig:
    fig.show()                     # opens in browser
    fig.write_image("gantt.png")   # save as image (requires kaleido)
```

Each horizontal bar represents one operation. Rows are jobs; colors represent machines.


## Screenshots of Gantt charts for sample schedules are in 
![Gantt Chart Example](src/screenshots/gantt_chart.png).

---

## Hugging Face Spaces Deployment

Deploy the environment as a live HuggingFace Space:

```bash
# From the project root (where openenv.yaml lives)
openenv push

# Or with options
openenv push --repo-id your-username/jss-env --private
```

Once deployed, your space exposes:

| Endpoint | Description |
|---|---|
| `/web` | Interactive UI for exploring the environment |
| `/docs` | Full OpenAPI/Swagger documentation |
| `/health` | Health check |
| `/ws` | WebSocket endpoint for persistent agent sessions |


## The live HuggingFace Space is shown in
![HuggingFace Space Status](src/screenshots/hf_space.png).

---

## .gitignore Recommendations

Add the following to your `.gitignore`:

```gitignore
# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
*.egg-info/
dist/
build/
.eggs/
*.egg

# Virtual environments
.venv/
venv/
env/

# Environment secrets — NEVER commit this
.env

# uv / pip
uv.lock          # optional: commit if you want reproducible builds, ignore if not
pip-wheel-metadata/

# Docker artifacts
*.tar

# IDE
.vscode/
.idea/
*.swp
*.swo
.DS_Store

# Test & coverage
.pytest_cache/
.coverage
htmlcov/

# Plotly / render outputs
*.html
gantt.png
gantt*.png

# Egg info (auto-generated)
openenv_jss.egg-info/
```

> ⚠️ **Never commit `.env`** — it contains your HuggingFace token.

---

## Known Issues & Checks

### Version mismatch fix

The original `server/requirements.txt` used `openenv[core]>=0.2.0` while `pyproject.toml` requires `openenv-core[core]>=0.2.2`. The root `requirements.txt` has been updated to use `openenv-core[core]>=0.2.2` consistently across all files.

### Verify no version conflicts

```bash
uv sync
uv pip check
```

### Common errors

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: my_env_v4` | Wrong import in inference.py | Use `from client import JssEnv` |
| `export: not valid in this context` | Comments or merged lines in `.env` | Remove all `#` comments, ensure one `KEY=VALUE` per line |
| `ValueError: Action X is not legal` | Agent chose a masked action | Always filter by `action_mask` before acting |
| `RuntimeError: Episode is already finished` | Called `step()` after `done=True` | Call `env.reset()` to start a new episode |
| `docker: image not found` | Docker image not built yet | Run `docker build -t jss-env:latest .` first |
| `assert self.machines > 1` | Bad instance file | Ensure instance file has ≥ 2 machines |

---

## License

Copyright © Meta Platforms, Inc. and affiliates. All rights reserved.  
Licensed under the BSD-style license — see `LICENSE` in the root directory.