"""Benchmark runner for the AI research agent.

Invokes `nat eval` (the built-in NAT evaluation CLI) against the running
guarded-server endpoint and scores responses with an LLM-as-judge.

Usage:
    python scripts/run_benchmark.py               # all 20 questions
    python scripts/run_benchmark.py --limit 5     # first 5 questions
    python scripts/run_benchmark.py --endpoint http://localhost:8080  # skip guardrails
    python scripts/run_benchmark.py --skip-eval   # inference only, no scoring

Equivalent CLI (run from repo root):
    .venv/bin/nat eval --config_file agent/workflows/research_eval.yml \\
        --endpoint http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
EVAL_CONFIG = ROOT / "agent" / "workflows" / "research_workflow.yml"
DATASET = ROOT / "benchmark" / "questions.json"
DEFAULT_ENDPOINT = "http://localhost:8000"


def _slice_dataset(dataset_path: Path, limit: int) -> Path:
    """Write a trimmed copy of the dataset and return its path."""
    with open(dataset_path) as f:
        items = json.load(f)
    items = items[:limit]
    tmp = ROOT / "benchmark" / "results" / "_subset.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(items, f, indent=2)
    return tmp


def _build_env() -> dict[str, str]:
    """Return env with API key (from docker/.env if needed) and macOS SSL cert fix."""
    env = os.environ.copy()
    # Load from docker/.env if NVIDIA_API_KEY is not already in the shell
    if not env.get("NVIDIA_API_KEY"):
        env_file = ROOT / "docker" / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    env.setdefault(k.strip(), v.strip())
    # macOS SSL cert fix
    if not env.get("SSL_CERT_FILE"):
        try:
            import certifi
            ca = certifi.where()
            env.setdefault("SSL_CERT_FILE", ca)
            env.setdefault("REQUESTS_CA_BUNDLE", ca)
        except ImportError:
            pass
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI research agent benchmark via nat eval.")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Run only the first N questions (default: all 20)."
    )
    parser.add_argument(
        "--endpoint", default=DEFAULT_ENDPOINT,
        help=f"Base URL of the agent endpoint (default: {DEFAULT_ENDPOINT})."
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Run inference only — skip LLM-as-judge scoring."
    )
    args = parser.parse_args()

    env = _build_env()
    if not env.get("NVIDIA_API_KEY"):
        print("ERROR: NVIDIA_API_KEY not set and not found in docker/.env", file=sys.stderr)
        sys.exit(1)

    dataset_path = _slice_dataset(DATASET, args.limit) if args.limit else DATASET

    nat_bin = Path(sys.executable).parent / "nat"
    cmd = [
        str(nat_bin), "eval",
        "--config_file", str(EVAL_CONFIG),
        "--endpoint", args.endpoint,
    ]
    if args.limit:
        cmd += ["--dataset", str(dataset_path)]
    if args.skip_eval:
        cmd += ["--skip_workflow"]

    result = subprocess.run(cmd, env=env, cwd=ROOT)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
