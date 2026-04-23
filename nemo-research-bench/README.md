# nemo-research-bench

An AI/ML research assistant built on the [NVIDIA NeMo Agent Toolkit](https://developer.nvidia.com/nemo-agent-toolkit). It answers questions by searching arXiv and HuggingFace Hub in real time, cites every source, and is protected by a NeMo Guardrails proxy that blocks jailbreak and off-topic requests.

## Architecture

```
Browser (:3000)
  └── nat-ui          Next.js chat UI
        └── guarded-server (:8000)   NeMo Guardrails proxy
              └── nat-agent (:8080)  NAT react_agent + arxiv_search + hf_search
Phoenix (:6006)        OpenTelemetry traces from nat-agent
```

The agent follows a ReAct loop: it calls `arxiv_search` then `hf_search`, then synthesises a structured answer with `Key Findings`, `Relevant Papers`, and `Relevant Models` sections.

## Quick Start

**Requirements:** Docker 24+, an NVIDIA API key from [build.nvidia.com](https://build.nvidia.com), 8 GB RAM.

```bash
# 1. Configure secrets
cp docker/.env.example docker/.env
#    edit docker/.env — paste your NVIDIA_API_KEY

# 2. Build images (~10 min first time)
make build

# 3. Start the stack
make up
```

| Service | URL |
|---------|-----|
| Chat UI | http://localhost:3000 |
| Guarded API | http://localhost:8000 |
| Agent API (no guardrails) | http://localhost:8080 |
| Phoenix traces | http://localhost:6006 |

```bash
make health   # wait until nat-agent is healthy (~60 s)
```

Ask a question:

```bash
curl -s -X POST http://localhost:8000/generate/full \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is LoRA fine-tuning?"}]}'
```

## Benchmark

20 AI/ML research questions with reference answers, scored by an LLM-as-judge (Nemotron Nano, binary 0/1).

```bash
make bench          # all 20 questions via guarded server  (~3 min)
make bench-agent    # all 20 questions direct to agent     (~3 min)
make bench-quick    # first 5 questions, quick smoke test  (~1 min)
make bench-pr       # first 5 questions, CI regression     (~1 min)
```

`make bench*` targets automatically load `NVIDIA_API_KEY` from `docker/.env` and apply the macOS SSL cert fix — no extra setup needed.

**Baseline score:** ~0.6–0.85 `answer_accuracy` on 20 questions (varies by NIM API response). The PR regression threshold is **≥ 0.8** on the 5-question subset.

Results land in `benchmark/results/`:
- `workflow_output.json` — per-question agent answers
- `answer_accuracy_output.json` — per-question judge scores and reasoning

## Guardrails

The guarded server (port 8000) applies two input rails before forwarding to the agent:

1. **Jailbreak detection** — NIM `nemoguard-jailbreak-detect`
2. **Topic safety** — Nemotron Nano classifies whether the question is AI/ML-related

Blocked requests receive a polite refusal in the same SSE format as normal answers.

```bash
make guarded-check   # smoke-test health + jailbreak + off-topic blocks
```

## Project Layout

```
agent/
  tools/                    arxiv_search and hf_search implementations
  workflows/
    research_workflow.yml   NAT agent config (LLM, tools, tracing)
    research_workflow.yml       Eval extension (dataset, langsmith_judge evaluator)
  guardrails/               NeMo Guardrails config and prompts
benchmark/
  questions.json            20 questions with reference answers
  results/                  Benchmark output (git-ignored)
docker/
  Dockerfile.agent          NAT agent image
  docker-compose.yml        Full stack wiring
  .env.example              API key template
scripts/
  guarded_server.py         FastAPI guardrails proxy
  run_benchmark.py          Benchmark runner (handles env + SSL)
  run_pr_eval.py            CI regression wrapper
```

## Development

```bash
# Install dev dependencies
uv pip install -e ".[dev]"

# Run tests
make test

# Lint
make lint

# Run agent locally (no Docker)
make agent-serve   # starts NAT on :8080
make guarded-local # starts guardrails proxy on :8000 (requires agent on :8080)
```

For full operations detail — logs, tracing, rebuilding, troubleshooting — see [RUNBOOK.md](RUNBOOK.md).
