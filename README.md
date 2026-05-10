# Multi-Agent Code Writer
### Planner · Executor · Evaluator — powered by LangGraph + Google Gemini

A production-ready multi-agent pipeline that takes a natural language coding task, plans it, writes the code, saves it to disk via a LangChain tool, and scores the result — all wired together as a LangGraph.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Agents](#agents)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Customization](#customization)

---

## Overview

This project implements a three-agent pipeline where each agent is a dedicated LangGraph node:

| Agent | Role | Key output |
|---|---|---|
| **Planner** | Designs the approach before any code is written | Structured `Plan` (language, steps, edge cases) |
| **Executor** | Follows the plan and writes the code; calls a tool to save it to disk | `output` (code string) + `output_file` (saved path) |
| **Evaluator** | Audits the code for bugs and quality; gates retries | `Evaluation` (score 1–10, verdict, bug list) |

If the Evaluator rejects the output (score < 7 or bugs found), a **conditional edge** routes back to the Executor with accumulated feedback. The Executor rewrites the code incorporating every prior critique, then the Evaluator scores again. This loop repeats up to `max_attempts` times before the pipeline ends regardless.

---

## Architecture

```
START
  │
  ▼
[Planner]         Analyzes task → produces Plan (language, approach, steps, edge_cases)
  │
  ▼
[Executor]        Follows plan → writes code → calls write_code_to_file tool → saves to disk
  │
  ▼
[Evaluator]       Scores output 1–10 → verdict: pass / needs_work / fail
  │
  ├── passed (score ≥ 7, no bugs) ──────────────────────────────► END
  │
  └── failed + attempts remain ──► [Executor] (retry with feedback)
                                        │
                                    [Evaluator]
                                        │
                                   (repeat or END)
```

The `write_code_to_file` tool is bound to the Executor's LLM via `llm.bind_tools([...])`. The LLM emits a structured tool-call block; the node executes it and captures the saved file path back into `AgentState`.

---

## Project Structure

```
multi_agent_project/
├── main.py                    # Entry point — configure and run tasks here
├── requirements.txt           # Python dependencies
│
├── agents/
│   ├── __init__.py            # Exports PlannerAgent, ExecutorAgent, EvaluatorAgent
│   ├── planner.py             # PlannerAgent — task → structured Plan (JSON)
│   ├── executor.py            # ExecutorAgent — plan → code + file write via tool
│   └── evaluator.py           # EvaluatorAgent — code → score, verdict, feedback
│
├── graph/
│   ├── __init__.py            # Exports build_graph, get_initial_state, AgentState, …
│   ├── state.py               # AgentState TypedDict — shared state across all nodes
│   ├── builder.py             # Builds & compiles the LangGraph StateGraph
│   └── conditions.py          # Conditional edge: should_retry_or_finish()
│
├── tools/
│   ├── __init__.py            # Exports write_code_to_file
│   └── file_writer.py         # Writes generated code to disk
│
└── utils/
    ├── __init__.py            # Exports print_header, print_result, print_graph_structure
    └── display.py             # Terminal pretty-print helpers
```

---

## Agents

### PlannerAgent

The first node. Receives the raw task string and returns a structured JSON plan.

Runs **once** per pipeline invocation. Its output is frozen into `state["plan"]` and never changes, even across retries.

---

### ExecutorAgent

The second node and the only agent with **tool access**. Uses `llm.bind_tools([write_code_to_file])` so the LLM can emit a structured tool call to persist its output directly to disk.

**What it does per run:**
1. Builds a prompt from the task, plan, and any prior feedback
2. Calls the LLM — which responds with a `write_code_to_file` tool call
3. Executes the tool call → file is written, absolute path is captured
4. Falls back to manual tool invocation if the LLM returns plain text

**On retry**, all previous Evaluator feedback is injected as `PREVIOUS ATTEMPT FEEDBACK` so the LLM can learn from every critique cumulatively.


---

### EvaluatorAgent

The third node and quality gate. Scores the Executor's output against the **original task only** — it never sees the Plan, preventing it from grading on a curve.

**Scoring rubric:**

| Score | Meaning |
|---|---|
| 9–10 | Production-ready, handles all edge cases, clean and idiomatic |
| 7–8  | Good, minor style issues or one non-critical missing case |
| 5–6  | Functional but notable gaps or code smells |
| 3–4  | Buggy or missing significant functionality |
| 1–2  | Fundamentally broken or completely off-task |

**Verdict rules:**

| Verdict | Condition | Pipeline action |
|---|---|---|
| `pass` | score ≥ 7 AND no bugs | → `END` |
| `needs_work` | score 4–6 OR bugs present | → retry if attempts remain |
| `fail` | score ≤ 3 | → retry if attempts remain |

This node also appends its feedback to `state["feedback_history"]` — a cumulative list the Executor reads on every retry.

---

## Installation

**1. Create a virtual environment (recommended)**

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**Dependencies:**

```
langgraph>=0.2.0
langchain>=0.3.0
langchain_google_genai>=0.3.0
langchain-core>=0.3.0
pydantic>=2.0.0
python-dotenv>=1.0.0
```

---

## Configuration

**Get a Google API key**

**Set the key** (choose one method):

```bash
# Option A — environment variable
export LLM_API_KEY=your_key_here

# Option B — .env file in the project root
echo "LLM_API_KEY=your_key_here" > .env
```

---

## Usage

**Run:**

```bash
python main.py
```

---

## Customization

**Change the LLM model** — pass `model=` to `build_graph()`:

```python
app = build_graph(model="gemini-1.5-pro", temperature=0.1)
```

**Change the retry ceiling** — pass `max_attempts=` to `get_initial_state()`:

```python
state = get_initial_state(task, max_attempts=5)
```


