# NVIDIA NeMo Ecosystem — Complete Learning Guide (v2)

> **Focus areas:** NeMo Agent Toolkit · Nemotron Models · NeMo Guardrails · NemoClaw · NeMo RL  
> **Last updated:** April 2026  
> **Version note:** v2 restructures the demo project portfolio based on a novelty and coverage review. See [Section 7: Project Portfolio Review](#7-project-portfolio-review) for the detailed rationale before the final project list.

---

## Table of Contents

1. [Ecosystem Map](#1-ecosystem-map)
2. [NeMo Agent Toolkit (NAT)](#2-nemo-agent-toolkit-nat)
3. [Nemotron Models](#3-nemotron-models)
4. [NeMo Guardrails](#4-nemo-guardrails)
5. [NemoClaw](#5-nemoclaw)
6. [NeMo RL](#6-nemo-rl)
7. [Project Portfolio Review](#7-project-portfolio-review)
8. [Demo Projects (Revised 7-Project Set)](#8-demo-projects-revised-7-project-set)
9. [Learning Roadmap Summary](#9-learning-roadmap-summary)

---

## 1. Ecosystem Map

The NeMo platform is broader than the five focus components. Understanding the full picture prevents redundant work when designing OSS projects.

```
┌──────────────────────────────────────────────────────────────────────┐
│                     NeMo Agent Toolkit (NAT)                         │
│    Orchestration · Observability · Eval · MCP/A2A · Profiling        │
├───────────────────────────┬──────────────────────────────────────────┤
│     NeMo Guardrails       │             NemoClaw                     │
│   Colang · 5 rail types   │  OpenClaw + Guardrails + Triton +        │
│   NIM safety models       │  OpenShell · Enterprise agent stack      │
├───────────────────────────┼──────────────────────────────────────────┤
│     NeMo Retriever        │         NeMo Data Designer               │
│  Extract · Embed · Rerank │  Synthetic data generation · SDG         │
│  GPU-accelerated RAG      │  Column config · Seed data · Scale       │
├───────────────────────────┴──────────────────────────────────────────┤
│                      Nemotron Models                                  │
│         Nano · Super · Ultra · Llama Nemotron · Speech               │
├──────────────────────────────────────────────────────────────────────┤
│                        NeMo RL + NeMo Gym                            │
│         Post-training · GRPO/DPO/SFT · RL environments              │
└──────────────────────────────────────────────────────────────────────┘
```

**Positioning of each layer:**

| Component | Role in the stack |
|---|---|
| NeMo RL + Gym | Train and post-train the models |
| Nemotron Models | The LLM/VLM/speech backbone |
| NeMo Data Designer | Generate synthetic training and eval data |
| NeMo Retriever | GPU-accelerated document extraction, embedding, reranking |
| NeMo Guardrails | Runtime safety policy engine |
| NeMo Agent Toolkit | Orchestrate, observe, evaluate, deploy agent workflows |
| NemoClaw | Enterprise packaging: OpenClaw + Guardrails + Triton + OpenShell |

---

## 2. NeMo Agent Toolkit (NAT)

### What it is

An open-source, framework-agnostic layer that adds observability, evaluation, profiling, and production deployment on top of any existing agent framework. It does not replace LangChain, CrewAI, or LlamaIndex — it amplifies them.

> **Note:** Previously called NVIDIA Agent Intelligence Toolkit (AIQ). Renamed in mid-2025. Same codebase and API.

### Core concepts

| Concept | Description |
|---|---|
| Workflow config (YAML) | Agents, tools, LLMs defined as config; `nat` CLI to run/serve/eval |
| Agent types | ReAct, ReWOO, Reasoning, Router |
| Framework plugins | `agentiq_langchain`, `agentiq_crewai`, `agentiq_llama_index`, `agentiq_agno` |
| MCP protocol | Consume MCP tools or publish NAT workflows as MCP servers via FastMCP |
| A2A protocol | Build teams of distributed agents with authentication |
| Profiler | Token usage, p95 latency, per-agent/tool breakdown |
| Sizing calculator | GPU cluster right-sizing from real profiler data |
| Evaluation harness | Gold-standard datasets, trajectory evaluators, RAG-specific evaluators |
| Observability | Phoenix tracing, OpenTelemetry, Weave, Langfuse |
| Security red-teaming | Prompt injection, jailbreak, tool poisoning detection |

### Suggested learning progression

1. Install NAT, run Hello World ReAct agent via `nat run`
2. Add a LangChain/LangGraph subagent; wire it into NAT workflow config
3. Enable Phoenix tracing; identify the slowest tool call in a 3-agent workflow
4. Build a 20-question gold-standard eval dataset; run the harness; identify failure modes
5. Run the sizing calculator across concurrency 1–32; interpret GPU recommendations
6. Deploy with `nat serve`; add auth + rate limiting; publish as MCP server

### Resources

| Resource | URL |
|---|---|
| GitHub repo | https://github.com/NVIDIA/NeMo-Agent-Toolkit |
| Official docs (v1.6) | https://docs.nvidia.com/nemo/agent-toolkit/latest/ |
| NVIDIA Developer page | https://developer.nvidia.com/nemo-agent-toolkit |
| DeepLearning.AI short course | https://www.deeplearning.ai/short-courses/nvidia-nat-making-agents-reliable/ |
| Tech Blog — custom agents | https://developer.nvidia.com/blog/how-to-build-custom-ai-agents-with-nvidia-nemo-agent-toolkit-open-source-library/ |
| Tech Blog — extending with Agno | https://developer.nvidia.com/blog/extending-nvidia-nemo-agent-toolkit-new-agentic-frameworks/ |

### Minimal workflow config

```yaml
functions:
  wikipedia_search:
    _type: wiki_search
    max_results: 3

llms:
  nim_llm:
    _type: nim
    model_name: meta/llama-3.1-70b-instruct
    temperature: 0.0

workflow:
  _type: react_agent
  tool_names: [wikipedia_search]
  llm_name: nim_llm
  verbose: true
  parse_agent_response_max_retries: 3
```

---

## 3. Nemotron Models

### What it is

NVIDIA's open-weight model family with transparent training data, weights, and recipes — designed specifically for agentic AI, high-throughput inference, and domain fine-tuning.

### Model landscape (April 2026)

#### Nemotron 3 family (flagship, Dec 2025)

| Model | Total params | Active params | Status |
|---|---|---|---|
| Nemotron 3 Nano | 30B | 3.2B | Available (HF + NIM) |
| Nemotron 3 Super | 100B | 10B | Released March 2026 |
| Nemotron 3 Ultra | 500B | 50B | Expected H1 2026 |

All use a **hybrid Mamba-Transformer MoE** architecture. Key properties:
- MoE decouples quality from per-token compute cost
- Mamba-2 layers (23 of 29) improve throughput at long context
- Up to 1M token context window
- Toggleable chain-of-thought via chat template flag (on/off reasoning mode)
- NVFP4 quantization on Blackwell for Super/Ultra

#### Other lines

| Line | Description |
|---|---|
| Llama Nemotron | Llama 3.x post-trained with NVIDIA reward models (Nano, Super, Ultra tiers) |
| Nemotron Speech | ASR, TTS, S2S, NMT models; deployed via NVIDIA Riva |
| Nemotron datasets | 10T+ tokens; Nemotron-CC, CC-Code, SFT samples — permissive licenses |

### Resources

| Resource | URL |
|---|---|
| Nemotron developer page | https://developer.nvidia.com/nemotron |
| Nemotron product page | https://www.nvidia.com/en-us/ai-data-science/foundation-models/nemotron/ |
| Nemotron 3 research page + technical reports | https://research.nvidia.com/labs/nemotron/Nemotron-3/ |
| Nemotron 3 Nano (HuggingFace) | https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 |
| Wikipedia model history overview | https://en.wikipedia.org/wiki/Nemotron |

---

## 4. NeMo Guardrails

### What it is

An open-source Python toolkit for adding programmable, runtime safety controls to LLM applications and agents. Rails are model-agnostic, defined in Colang, and stackable in any combination. Works out of the box with Nemotron NIM safety models.

### The five rail types

| Rail | Intercepts | Example |
|---|---|---|
| Input | User input → LLM | PII masking, jailbreak detection |
| Dialog | LLM prompting strategy | Topic blocking, forced conversation paths |
| Retrieval | RAG chunks → LLM | Reject off-topic or sensitive documents |
| Execution | Tool call inputs/outputs | Block dangerous agent tool invocations |
| Output | LLM response → user | Hallucination detection, content safety |

### Colang

Purpose-built dialogue modeling language for defining safety flows. Two versions:
- **Colang 1.0** — default, simpler syntax. Start here.
- **Colang 2.0** — more expressive flow control for complex multi-turn policies.

```colang
# Block political topics (Colang 1.0)
define user ask about politics
  "What do you think about the election?"
  "Who should I vote for?"

define bot decline to discuss politics
  "I'm not able to discuss political topics. How else can I help?"

define flow politics
  user ask about politics
  bot decline to discuss politics
```

### Built-in Nemotron NIM guardrails

| NIM | Purpose |
|---|---|
| Nemotron Content Safety | Multi-class content harm detection |
| Nemotron Topic Control | Domain restriction enforcement |
| Nemotron Jailbreak Detect | Adversarial prompt detection |

### Suggested learning progression

1. Topic restriction + jailbreak detection input rail — basic guardrailed chatbot
2. Output rail for hallucination/factual grounding on a RAG pipeline
3. Custom Colang 2.0 flows for multi-step, authentication-gated workflows
4. Execution rails for agents with tool calls — prevent dangerous invocations
5. LangChain integration via `RunnableRails` wrapper
6. Measure latency impact using the built-in evaluation tools
7. Deploy as NIM microservice or Docker container

### Resources

| Resource | URL |
|---|---|
| GitHub repo | https://github.com/NVIDIA-NeMo/Guardrails |
| Official docs | https://docs.nvidia.com/nemo/guardrails/latest/index.html |
| NVIDIA Developer page | https://developer.nvidia.com/nemo-guardrails |

---

## 5. NemoClaw

### What it is

NVIDIA's enterprise integration of **OpenClaw** — announced by Jensen Huang at GTC on March 17, 2026. NemoClaw bundles the OpenClaw agent runtime with NeMo Guardrails, Triton Inference Server, OpenShell (a new open-source security runtime), and multi-GPU scaling tuned for H100/H200 clusters.

> **Maturity note:** Announced at GTC 2026 and very early in its documentation lifecycle. Learn OpenClaw and NeMo Guardrails first — they are the stable substrate.

### Architecture layers

```
NeMo Agent Toolkit (observability layer)
        ↑
NeMo Guardrails (dialog + execution + output rails)
        ↑
OpenShell / OpenShield (network + privacy policy enforcement)
        ↑
OpenClaw runtime (perceive → plan → act → reflect)
        ↑
Triton Inference Server + Nemotron NIM (3–4× throughput vs vanilla OpenClaw)
```

### What NemoClaw adds over vanilla OpenClaw

| Feature | OpenClaw (OSS) | NemoClaw (enterprise) |
|---|---|---|
| Agent loop, memory, skills | ✅ | ✅ |
| Safety guardrails | ❌ | ✅ NeMo Guardrails |
| Multi-GPU inference | ❌ | ✅ Triton |
| Network/privacy policy | ❌ | ✅ OpenShell |
| Enterprise SSO + audit logs | ❌ | ✅ |
| OpenTelemetry DAG visualizer | ❌ | ✅ |
| Commercial support | ❌ | ✅ |

### Suggested learning progression

1. Learn OpenClaw — perceive-plan-act-reflect loop, memory API, tool interface
2. Master NeMo Guardrails execution rails (the key differentiator NemoClaw adds)
3. Install the NemoClaw stack (single command: OpenClaw + Nemotron NIM + OpenShell)
4. Configure OpenShell policies — network access rules, data routing constraints
5. Integrate Triton — benchmark throughput gain on your workload
6. Explore enterprise security integrations: Cisco, CrowdStrike, Microsoft Security

### Resources

| Resource | URL |
|---|---|
| GTC 2026 NemoClaw announcement | https://thenewstack.io/nemoclaw-openclaw-with-guardrails/ |
| NVIDIA GTC 2026 | https://www.nvidia.com/en-us/events/gtc/ |
| NeMo + NemoClaw enterprise guide | https://www.blockchain-council.org/blockchain/nvidia-nemo-custom-llms-fine-tuning-guardrails-enterprise-use-cases/ |

---

## 6. NeMo RL

### What it is

The re-architected successor to NeMo Aligner — NVIDIA's open-source, scalable post-training library for RL on LLMs and VLMs. Uses Ray for distributed orchestration, supports DTensor (FSDP2) and Megatron backends, and integrates with NeMo Gym for RL training environments. Used to train the RLVR stage of Nemotron 3 Nano.

### Algorithms supported

| Algorithm | Use case |
|---|---|
| GRPO / GSPO / DAPO | Primary algorithms for reasoning model training — no value network needed |
| SFT + LoRA | Supervised fine-tuning; parameter-efficient variants |
| DPO | Alignment without a reward model |
| On-policy distillation | Align student to teacher via KL — near-teacher quality at lower cost |
| Multi-turn RL | Tool-use, games, agentic task training |

### Training backends

| Backend | When to use |
|---|---|
| DTensor (FSDP2) | ≤70B, HuggingFace-native, easier setup |
| Megatron Core | 100B+, 6D parallelism, requires checkpoint conversion |
| vLLM rollout | High-throughput generation during experience collection |
| Megatron rollout | Eliminates weight conversion between train and infer |

### NeMo Gym

Companion library for building RL training environments. Provides infrastructure for multi-step, multi-turn, user-modeling RL scenarios. Was used to generate all RLVR data during Nemotron 3 Nano training. Ships with 10+ environments.

### Suggested learning progression

1. DeepScaleR GRPO recipe — 1.5B math reasoning (3-stage: 8K → 16K → 24K context)
2. SFT on OpenMathInstruct-2 — supervised baseline before adding RL
3. Custom NeMo Gym environment with a verifiable reward function
4. Scale to multi-node on Slurm or Kubernetes; configure Ray cluster
5. Megatron backend for 70B+ model; practice checkpoint resharding
6. On-policy distillation — student aligned to large teacher via KL

### Resources

| Resource | URL |
|---|---|
| NeMo RL GitHub | https://github.com/NVIDIA-NeMo/RL |
| NeMo RL docs | https://docs.nvidia.com/nemo/rl/latest/index.html |
| NeMo Gym GitHub | https://github.com/NVIDIA-NeMo/Gym |
| DeepScaleR GRPO walkthrough | https://nvidia-nemo.github.io/blog/2025/07/08/nemo-rl-deepscaler-grpo/ |
| NVIDIA-NeMo GitHub org | https://github.com/NVIDIA-NeMo |

### Quick start

```bash
git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl
cd nemo-rl && pip install uv

# Stage 1 — 8K context
uv run examples/run_grpo_math.py \
  --config=examples/configs/grpo-deepscaler-1.5b-8K.yaml
```

---

## 7. Project Portfolio Review

Before proposing the final project list, this section documents the novelty assessment of the original five projects and explains the reshaping decisions.

### Original 5 projects — verdict

| Project | Verdict | Issue |
|---|---|---|
| `nemo-research-agent` | ✅ Keep, but narrow the differentiator | STORM already does report generation. Value is only high if citation verification, guardrailed retrieval, and observability are all present and benchmarked. |
| `nemotron-rl-gym-suite` | ✅ Keep, reduce scope | NeMo Gym and NeMo RL already exist. Novelty is entirely in the environments and reward design. Reduce first release to 2–3 excellent, truly executable environments rather than 5–10 sketched ones. |
| `guardrails-cookbook` | ✅ Strong as-is | Most valuable if every recipe has latency benchmarks, adversarial test sets, and a minimal integration path. Don't just teach the API. |
| `nemo-agent-eval-bench` | ✅ Strongest idea | No agreed public benchmark for multi-agent reliability + safety + latency + cost. Pairs naturally with the research agent as its evaluation layer. |
| `nemoclaw-starter-kit` | ⚠️ Reframe | NemoClaw and OpenShell are already official NVIDIA OSS. OpenShell has its own community repo. Useful as an opinionated enterprise deployment pack, but not a moonshot. Frame as an upstream-friendly contribution rather than a standalone flagship. |

### What the original portfolio missed

Two large NeMo platform areas had no coverage:

1. **NeMo Data Designer** — purpose-built for synthetic data generation. No OSS project in the community currently provides opinionated, domain-specific data flywheel patterns built on Data Designer. High-value gap.

2. **NeMo Retriever** — GPU-accelerated extraction, embedding, and reranking. The official RAG Blueprint is a general-purpose starting point. A domain-hardened, privacy-first RAG lab with Guardrails and Agent Toolkit integrated would fill a real gap that the Blueprint intentionally leaves open.

### Reshaping decisions

1. **Merge projects 1 + 4** → `nemo-research-bench`. The research agent and its evaluator belong in one repo — the agent is the benchmark's reference implementation.
2. **Keep project 3** (`guardrails-cookbook`) as a standalone.
3. **Keep project 2** (`nemotron-rl-gym-suite`) but cap the first release at 3 environments.
4. **Reframe project 5** (`nemoclaw-starter-kit`) as an enterprise deployment contribution pack, not a moonshot.
5. **Add new project: `nemo-data-flywheel-lab`** — built on NeMo Data Designer. Covers the synthetic data gap.
6. **Add new project: `nemo-private-rag-lab`** — built on NeMo Retriever + Guardrails + Agent Toolkit. Covers the domain-hardened RAG gap.
7. **Add new project: `nemotron-serving-optimizer`** — a benchmarking and optimization toolkit for Nemotron serving on vLLM/TRT-LLM/Triton. Covers the inference optimization gap.

### Final 7-project coverage map

| Project | Primary NeMo components covered |
|---|---|
| `nemo-research-bench` | Agent Toolkit, Guardrails, Nemotron |
| `guardrails-cookbook` | Guardrails |
| `nemotron-rl-gym-suite` | NeMo RL, NeMo Gym |
| `nemoclaw-deploy-pack` | NemoClaw, OpenShell, Triton |
| `nemo-data-flywheel-lab` | Data Designer, NeMo RL, NeMo Evaluator |
| `nemo-private-rag-lab` | NeMo Retriever, Guardrails, Agent Toolkit |
| `nemotron-serving-optimizer` | Nemotron, Triton, TensorRT-LLM, vLLM |

---

## 8. Demo Projects (Revised 7-Project Set)

---

### Project 1 — `nemo-research-bench`

**What it is:** A guardrailed research agent and its benchmark, in a single repo. The agent is the reference implementation that the benchmark measures.

**The research agent:** Takes a scientific or enterprise research question, queries arXiv/Semantic Scholar/internal docs, synthesizes findings with citation verification, and produces a structured report with source traceability. Deployed as an API via `nat serve`.

**The benchmark:** Evaluates the agent on four axes — factual accuracy (citation verification pass rate), safety (guardrail bypass rate on adversarial prompts), latency (p50/p95 workflow runtime), and cost (tokens per correct citation). Includes 300+ test cases across five domains.

**Why this is novel:** STORM already generates citation-backed reports. The novel contribution here is the combination of:
- Execution-level citation verification as an output rail (not post-hoc checking)
- A public, reproducible benchmark with adversarial safety test cases
- NAT observability integrated from the start (every run is traced)
- The benchmark test suite published as a HuggingFace dataset so others can run it on their own agents

**Components:** NeMo Agent Toolkit · NeMo Guardrails (output rail, retrieval rail) · Nemotron 3 Nano via NIM · LangGraph subagent

**Repo structure:**
```
nemo-research-bench/
├── agent/
│   ├── workflows/          # NAT YAML configs
│   ├── guardrails/         # Colang flows (citation rail, topic rail)
│   └── tools/              # arXiv, Semantic Scholar, internal doc connectors
├── benchmark/
│   ├── datasets/           # 300+ test cases (HF dataset)
│   ├── evaluators/         # Factual accuracy, safety, latency, cost
│   └── leaderboard/        # GitHub Pages static leaderboard
├── evals/                  # NAT eval harness configs
├── docker/                 # Compose for local dev
└── notebooks/              # Getting started walkthrough
```

**Release checklist:**
- [ ] Apache 2.0 license
- [ ] Test suite published to HuggingFace datasets
- [ ] GitHub Actions: eval regression on every PR (safety bypass rate must not increase)
- [ ] Public leaderboard (GitHub Pages or HF Spaces)
- [ ] Docker Compose for zero-config local run
- [ ] `nat serve` config for one-command API deployment

---

### Project 2 — `guardrails-cookbook`

**What it is:** A library of production-grade, benchmarked Colang recipes for regulated enterprise domains — not tutorials, but drop-in configurations with adversarial test sets and latency numbers.

**Why this is novel:** The official NeMo Guardrails repo and Guardrails AI cover the API basics. The gap is domain-specific, tested, and deployable recipes that an enterprise team can adopt with confidence. Every recipe in this cookbook ships with:
- Measured latency overhead vs no-guardrails baseline
- An adversarial test set proving the rail actually works
- A minimal integration example for LangChain/LangGraph

**Recipes (v1.0):**

| Recipe | Domain | Key rails |
|---|---|---|
| `pii_gdpr` | EU GDPR compliance | Input: PII detection + redaction; Output: PII audit log |
| `financial_advice` | Finance / SEC | Output: disclaimer injection; Dialog: advice-scope restriction |
| `healthcare_hipaa` | Healthcare | Input: PHI masking; Retrieval: clinical data access control |
| `multi_tenant` | SaaS platforms | Execution: org-scoped tool access; Dialog: tenant isolation |
| `agentic_sandbox` | Autonomous agents | Execution: tool call allow-listing; Output: action audit trail |
| `multilingual_safety` | Global deployments | Input: language detection + per-language safety models |

**Components:** NeMo Guardrails · Nemotron NIM (Content Safety, Topic Control, Jailbreak Detect) · LangChain/LangGraph integration

**Repo structure:**
```
guardrails-cookbook/
├── recipes/
│   ├── pii_gdpr/
│   │   ├── config.yml
│   │   ├── flows.co             # Colang flows
│   │   ├── adversarial_tests/   # Test cases that must be blocked
│   │   └── benchmarks/          # Latency measurements
│   ├── financial_advice/
│   ├── healthcare_hipaa/
│   ├── multi_tenant/
│   ├── agentic_sandbox/
│   └── multilingual_safety/
├── integrations/
│   ├── langchain/
│   └── langgraph/
└── scripts/
    └── benchmark_runner.py      # Runs all latency benchmarks
```

**Release checklist:**
- [ ] Apache 2.0 license
- [ ] Each recipe: latency numbers, bypass rate, adversarial test set
- [ ] Published to PyPI as `guardrails-cookbook`
- [ ] GitHub Actions: adversarial test regression on PRs
- [ ] One blog post per recipe (NVIDIA Developer Blog submissions welcome)

---

### Project 3 — `nemotron-rl-gym-suite`

**What it is:** A curated collection of NeMo Gym environments for training reasoning models on domain-specific, verifiable tasks — in domains where RLVR environments don't yet exist publicly.

**Why this is novel:** NeMo Gym exists and NeMo RL exists. The value is entirely in the quality of the environments and reward design. The public RLVR landscape (AgentBench, SWE-bench, GAIA) focuses on general tasks, software repair, and multi-step assistant work — not domain-specific verifiable rewards. This project fills that gap for three high-value domains.

**v1.0 scope: 3 environments (not 5–10):**

| Environment | Domain | Reward signal |
|---|---|---|
| `legal-reasoning-env` | Contract clause analysis | Structured answer match against verified legal outcomes |
| `code-debug-env` | Code repair | Unit test pass rate (executable, not LLM-judged) |
| `med-triage-env` | Clinical prioritization | Validated priority score vs expert consensus panel |

**Each environment ships with:**
- A curated, publicly licensable dataset
- A verifiable, executable reward function (no LLM-as-judge for primary reward)
- A reference GRPO training recipe tested on DTensor backend
- SFT baseline checkpoint for comparison
- Evaluation harness with domain-specific metrics

**Components:** NeMo RL · NeMo Gym · Nemotron datasets (for initialization data)

**Repo structure:**
```
nemotron-rl-gym-suite/
├── environments/
│   ├── legal_reasoning/
│   │   ├── env.py              # NeMo Gym environment
│   │   ├── reward.py           # Verifiable reward function
│   │   ├── dataset/            # Curated training data
│   │   └── README.md
│   ├── code_debug/
│   └── med_triage/
├── recipes/
│   ├── grpo_legal.yaml
│   ├── grpo_code_debug.yaml
│   └── grpo_med_triage.yaml
├── baselines/                  # SFT baselines per environment
├── benchmarks/                 # Evaluation harness
└── CONTRIBUTING.md             # How to add a new environment
```

**Release checklist:**
- [ ] Apache 2.0 license
- [ ] All datasets published to HuggingFace
- [ ] Trained checkpoints published to HuggingFace (Nemotron 3 Nano fine-tuned per env)
- [ ] Weights & Biases integration for reproducible training runs
- [ ] Contribution guide for new environments
- [ ] Technical writeup comparing performance against SFT baseline

---

### Project 4 — `nemoclaw-deploy-pack`

**What it is:** An opinionated, upstream-friendly deployment pack for NemoClaw — Docker Compose + Helm charts + OpenShell policy templates + three reference agent workflows. Intended as a contribution to the NemoClaw/OpenShell ecosystem, not a competing project.

**Why this is the right framing:** NemoClaw and OpenShell are already official NVIDIA OSS. OpenHands/OpenDevin covers similar ground for general coding agents. The value here is not a new framework — it's the policy templates, Helm charts, and polished enterprise workflows that enterprises need to go from "NemoClaw installed" to "NemoClaw running in production."

**Three reference agent workflows:**

| Workflow | Use case | What it demonstrates |
|---|---|---|
| `it-automation` | IT ticket triage + runbook execution | OpenShell network policy; execution rails limiting tool scope |
| `doc-processing` | Contract review + data extraction | Retrieval rails filtering sensitive sections; output audit logging |
| `customer-support` | Multi-turn support with escalation | Dialog rails enforcing response scope; A2A handoff to human agent |

**Components:** NemoClaw · OpenShell · NeMo Guardrails · Triton Inference Server · NeMo Agent Toolkit

**Repo structure:**
```
nemoclaw-deploy-pack/
├── docker/
│   └── docker-compose.yml      # Full stack: OpenClaw + Triton + Guardrails + NAT
├── helm/
│   └── nemoclaw/               # Production Kubernetes chart
├── policies/
│   ├── openShell/
│   │   ├── network_allow.yaml   # Which external hosts agents can reach
│   │   ├── data_privacy.yaml    # PII handling and routing rules
│   │   └── tool_scope.yaml      # Per-agent tool allow-list
│   └── guardrails/
│       ├── it_automation.co
│       ├── doc_processing.co
│       └── customer_support.co
├── agents/
│   ├── it_automation/
│   ├── doc_processing/
│   └── customer_support/
└── monitoring/
    ├── grafana_dashboards/      # Agent throughput, rail trigger rate
    └── prometheus_rules/
```

**Release checklist:**
- [ ] MIT license
- [ ] Works with Nemotron 3 Nano NIM (free tier on build.nvidia.com)
- [ ] Docker Compose runs with a single command (`make up`)
- [ ] Integration tests covering all three agent workflows
- [ ] Grafana dashboard exported and importable from JSON

---

### Project 5 — `nemo-data-flywheel-lab`

**What it is:** An end-to-end demonstration of NeMo Platform's synthetic data flywheel — from raw domain data through synthetic dataset generation, supervised fine-tuning, RLVR post-training, and automated evaluation. Designed to be the community's reference implementation for the data-flywheel pattern.

**Why this is novel:** NeMo Data Designer, NeMo RL, and NeMo Evaluator all exist as official tools. What doesn't exist is a clear, working, reproducible example of how they connect in a closed loop for a non-trivial domain. This project makes the flywheel pattern concrete and cloneable.

**The flywheel loop:**
```
Raw domain data (PDFs, logs, Q/A pairs)
        ↓
NeMo Data Designer (synthetic data generation at scale)
        ↓
NeMo RL — SFT on generated data
        ↓
NeMo RL — GRPO post-training with verifiable reward
        ↓
NeMo Evaluator — benchmark the fine-tuned model
        ↓
Identify weak spots → seed new Data Designer jobs
        ↑_______________ loop back ________________|
```

**v1.0 domain: customer support / helpdesk**
- Seed data: 500 real (anonymized) support tickets
- Data Designer generates 50K synthetic Q/A pairs with persona diversity
- SFT on synthetic data, then GRPO on ticket-resolution reward
- Evaluator measures first-contact resolution rate vs SFT-only baseline

**Components:** NeMo Data Designer · NeMo RL (GRPO + SFT) · NeMo Gym (reward env) · NeMo Evaluator · Nemotron 3 Nano

**Repo structure:**
```
nemo-data-flywheel-lab/
├── data/
│   ├── seed/                   # Anonymized seed dataset
│   └── generated/              # Placeholder for Data Designer output
├── designer/
│   ├── column_config.yaml      # Data Designer column definitions
│   └── persona_config.yaml     # Persona diversity configuration
├── training/
│   ├── sft_config.yaml         # NeMo RL SFT recipe
│   └── grpo_config.yaml        # NeMo RL GRPO recipe
├── reward/
│   └── support_env.py          # NeMo Gym reward environment
├── evaluation/
│   └── eval_config.yaml        # NeMo Evaluator config
├── scripts/
│   └── run_flywheel.sh         # One-command end-to-end run
└── notebooks/
    └── flywheel_walkthrough.ipynb
```

**Release checklist:**
- [ ] Apache 2.0 license
- [ ] Seed dataset published to HuggingFace (anonymized)
- [ ] End-to-end script runnable on a single 8×GPU node
- [ ] Comparison table: base model vs SFT-only vs SFT+GRPO on eval metrics
- [ ] Blog post / technical writeup submitted to NVIDIA Developer Blog

---

### Project 6 — `nemo-private-rag-lab`

**What it is:** A production-grade, privacy-first enterprise RAG system built on NeMo Retriever, hardened with NeMo Guardrails, and orchestrated via the NeMo Agent Toolkit. Designed for regulated industries where the official NVIDIA RAG Blueprint is intentionally too generic.

**Why this is novel:** The NVIDIA RAG Blueprint (github.com/NVIDIA-AI-Blueprints/rag) is an excellent general starting point. This project goes further in three specific directions that the Blueprint deliberately leaves to the user:
1. **Privacy hardening** — retrieval rails that prevent cross-tenant data leakage; PII redaction before chunking
2. **Domain eval harness** — RAGAS + custom domain evaluators measuring retrieval accuracy on domain-specific corpora
3. **Agentic retrieval** — multi-hop retrieval via NAT agents (not single-pass vector search)

**The three stages:**

| Stage | What it builds |
|---|---|
| Ingest | GPU-accelerated multimodal extraction (PDF, tables, charts) via NeMo Retriever; PII redaction before embedding |
| Retrieve | Hybrid search (dense + BM25) + Nemotron reranker; retrieval rails for access control |
| Generate | Nemotron LLM with output guardrails; NAT agent for multi-hop queries; full citation tracing |

**Target domains (v1.0): Legal and Healthcare**
- Legal: contract corpus — clause extraction, cross-document reasoning
- Healthcare: clinical notes — HIPAA-aligned PII handling, grounded clinical Q/A

**Components:** NeMo Retriever (extraction, embedding, reranking) · NeMo Guardrails (retrieval + output rails) · NeMo Agent Toolkit (multi-hop agentic retrieval, eval harness) · Nemotron models (embedding, reranking, generation)

**Repo structure:**
```
nemo-private-rag-lab/
├── ingest/
│   ├── extract_pipeline.py     # NeMo Retriever multimodal extraction
│   ├── pii_redact.py           # PII scrubbing before embedding
│   └── chunk_config.yaml       # Chunk size and strategy config
├── retriever/
│   ├── embed_config.yaml       # Nemotron embedding model config
│   ├── rerank_config.yaml      # Nemotron reranker config
│   └── access_control.py       # Tenant-scoped retrieval filter
├── guardrails/
│   ├── retrieval_rail.co       # Block cross-tenant document access
│   └── output_rail.co          # Citation hallucination detection
├── agents/
│   ├── single_hop_workflow.yml # NAT single-hop RAG config
│   └── multi_hop_workflow.yml  # NAT multi-hop agentic RAG config
├── evaluation/
│   ├── ragas_config.yaml       # RAGAS evaluation config
│   ├── domain_evaluators/      # Legal + healthcare custom evaluators
│   └── adversarial_tests/      # Cross-tenant access attempt tests
├── domains/
│   ├── legal/                  # Legal-specific configs and prompts
│   └── healthcare/             # HIPAA-aligned configs and prompts
└── docker/
    └── docker-compose.yml
```

**Release checklist:**
- [ ] Apache 2.0 license
- [ ] Synthetic test corpus for both domains (HuggingFace)
- [ ] RAGAS + custom evaluator results published as benchmark
- [ ] Adversarial cross-tenant retrieval tests (must all fail to retrieve)
- [ ] Docker Compose: full stack running locally with Milvus vector DB
- [ ] Architecture diagram showing the full ingest-retrieve-generate flow

---

### Project 7 — `nemotron-serving-optimizer`

**What it is:** A benchmarking and optimization toolkit that systematically measures Nemotron model serving performance across all major inference backends — vLLM, TensorRT-LLM, Triton, and Ollama — and produces actionable deployment recommendations.

**Why this is novel:** Artificial Analysis and independent benchmarks compare model quality. No open-source tool specifically benchmarks Nemotron models across backends, quantization levels, and batch sizes, then recommends an optimal serving configuration for a given latency/cost SLO. The NAT sizing calculator does this at the agent-workflow level; this project does it at the raw model-serving level.

**What it measures:**

| Dimension | Metrics |
|---|---|
| Throughput | Tokens/second at varying batch sizes and concurrency |
| Latency | TTFT (time to first token), p50/p95/p99 total latency |
| Memory | GPU VRAM usage per configuration |
| Accuracy | Benchmark scores (MMLU, HumanEval, domain tasks) vs FP16 baseline |
| Cost | Estimated $/1M tokens on H100 and A100 at measured throughput |

**Backends benchmarked:**

| Backend | Quantizations tested |
|---|---|
| vLLM | BF16, FP8, INT4 (AWQ) |
| TensorRT-LLM | FP16, FP8, INT8, INT4 |
| Triton + TensorRT-LLM | Production serving config |
| Ollama | Q4_K_M, Q5_K_M, Q8_0 |

**Components:** Nemotron 3 Nano + Super · TensorRT-LLM · Triton Inference Server · vLLM · Ollama

**Repo structure:**
```
nemotron-serving-optimizer/
├── benchmarks/
│   ├── throughput/             # Sweep: batch size × concurrency × backend
│   ├── latency/                # TTFT + end-to-end latency distributions
│   └── accuracy/               # MMLU, HumanEval, domain benchmark scores
├── runners/
│   ├── vllm_runner.py
│   ├── trtllm_runner.py
│   ├── triton_runner.py
│   └── ollama_runner.py
├── optimizer/
│   └── recommend.py            # Given SLO → output optimal config
├── results/
│   └── published/              # Pre-run results for Nemotron 3 Nano (H100, A100)
├── dashboards/
│   └── grafana_benchmark.json  # Importable Grafana dashboard
└── scripts/
    └── run_full_sweep.sh       # End-to-end benchmark runner
```

**Release checklist:**
- [ ] Apache 2.0 license
- [ ] Pre-run results published (H100 + A100) for Nemotron 3 Nano as JSON + CSV
- [ ] Grafana dashboard importable from JSON
- [ ] GitHub Actions: runs a minimal benchmark suite on each PR (single-GPU subset)
- [ ] `recommend.py` — give it a target p95 latency and tokens/sec → get optimal config
- [ ] Published benchmark results on HuggingFace model card as a community resource

---

## 9. Learning Roadmap Summary

### Recommended sequence (14–18 weeks)

| Weeks | Focus | Milestone |
|---|---|---|
| 1–2 | Foundations | PyTorch FSDP, HuggingFace transformers, Hydra config. Run Nemotron 3 Nano via vLLM. |
| 3–4 | NeMo Guardrails | Colang 1.0 flows, five rail types, NIM safety models. Guardrailed chatbot with topic control + PII redaction. |
| 5–7 | NeMo Agent Toolkit | Workflow YAML, ReAct/ReWOO agents, Phoenix tracing, eval harness. 3-agent NAT workflow with eval dataset. |
| 8–9 | Nemotron Models | MoE architecture, reasoning mode, NIM deployment, fine-tuning data. Domain SFT on Nemotron 3 Nano. |
| 10–11 | NeMo Data Designer | Column config, seed data, SDG at scale. 10K-row synthetic domain dataset. |
| 12–13 | NeMo Retriever | Extraction, embedding, reranking, cuVS vector DB. Domain RAG pipeline with reranker. |
| 14–16 | NeMo RL | GRPO, DTensor backend, Ray, NeMo Gym. DeepScaleR GRPO run; custom reward environment. |
| 17–18 | NemoClaw | OpenClaw runtime, OpenShell policies, Triton. NemoClaw stack running an IT automation agent. |

### Common sticking points

| Stage | Issue | Fix |
|---|---|---|
| Guardrails | Colang flow never triggers | Check canonical form message mapping; use `--verbose` flag |
| NAT | YAML config errors on startup | Run `nat validate --config_file ...` before `nat run` |
| Data Designer | Column prompt returns low-diversity output | Add persona samplers and subcategory samplers; seed with real examples |
| NeMo Retriever | Poor retrieval accuracy on tables/charts | Use multimodal extraction (NeMo Retriever extraction microservice, not raw text parser) |
| NeMo RL | OOM on GRPO generation | Reduce `generation_batch_size`; enable `fsdp_offload_enabled: true` |
| NeMo RL | DTensor vs Megatron confusion | Use DTensor for ≤70B HF-native models; Megatron only for 100B+ |
| Nemotron 3 Nano | Slow inference on a single GPU | Enable FP8 quantization; use `tensor_parallel_size ≥ 2` in vLLM |
| NemoClaw | Sparse documentation | Stable substrate is OpenClaw + NeMo Guardrails; NemoClaw-specific docs maturing through H1 2026 |

### Community and staying current

| Resource | Purpose |
|---|---|
| NVIDIA Developer Blog | https://developer.nvidia.com/blog — major release announcements |
| NVIDIA-NeMo GitHub Org | https://github.com/NVIDIA-NeMo — all repos, issues, discussions |
| NVIDIA Developer Forums | https://forums.developer.nvidia.com |
| HuggingFace NVIDIA org | https://huggingface.co/nvidia — model and dataset releases |
| Artificial Analysis | https://artificialanalysis.ai — independent Nemotron benchmarks |

---

*This guide reflects the state of the NeMo ecosystem as of April 2026. NemoClaw documentation is maturing rapidly through H1 2026 — re-check the NVIDIA-NeMo GitHub org and GTC session recordings for the latest state.*