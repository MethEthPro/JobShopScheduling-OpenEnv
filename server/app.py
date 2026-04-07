# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""
FastAPI application for the Job Shop Scheduling Environment.

Endpoints:
    POST /reset   — Reset the environment
    POST /step    — Execute an action
    GET  /state   — Get current environment state
    GET  /schema  — Get action/observation schemas
    WS   /ws      — WebSocket endpoint for persistent sessions

Usage:
    # Development:
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

    # Production:
    uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 4

    # Or directly:
    python -m server.app
"""
import os

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:
    raise ImportError(
        "openenv is required. Install with:\n    uv sync"
    ) from e

try:
    from ..models import JssAction, JssObservation
    from .jss_environment import JssEnvironment
except (ModuleNotFoundError, ImportError):
    from models import JssAction, JssObservation
    from server.jss_environment import JssEnvironment


# ---------------------------------------------------------------------------
# Factory function — called once per WebSocket session to create a fresh env
# ---------------------------------------------------------------------------

def create_jss_environment() -> JssEnvironment:
    """
    Factory that creates a JssEnvironment per session.

    Reads optional config from environment variables:
        JSS_INSTANCE_PATH — path to the problem instance file
                            (defaults to the bundled ta80 instance)
    """
    instance_path = os.getenv("JSS_INSTANCE_PATH", None)
    return JssEnvironment(instance_path=instance_path)


# ---------------------------------------------------------------------------
# Create the FastAPI app
# ---------------------------------------------------------------------------

app = create_app(
    create_jss_environment,     # factory function — one env per session
    JssAction,
    JssObservation,
    env_name="jss",
    max_concurrent_envs=10,     # allow up to 10 parallel WebSocket sessions
)


def main():
    """
    Entry point for direct execution.
    """
    import uvicorn
    # Use environment variables or defaults
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host=host, port=port)

if __name__ == '__main__':
    main()