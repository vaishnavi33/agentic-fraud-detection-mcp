# Agentic Fraud Detection Engine (MCP Orchestrated)

This repository implements a production-oriented, self-reflective multi-agent fraud detection system with an MCP (Model Context Protocol)-style orchestration layer written in Python.

## Features

- Clean, modular architecture (`agents/`, `mcp/`, `tools/`)
- Transaction parsing from `data/transactions.txt`
- Policy retrieval from unstructured `data/policies/*.txt` (keyword-based)
- Semi-structured risk rules from `data/rules.txt`
- Multi-agent pipeline:
  - Orchestrator -> Planner -> Executor -> Critic -> Refiner (optional) -> Critic -> Final Validator
- Strict final output schema:
  - `decision`, `confidence`, `reasoning`, `policy_citations`
- Logging for planner, executor, critic score, and refinement steps

## Running

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Configure environment

For real LLM calls:

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"
```

If you omit `OPENAI_API_KEY`, the system runs in `mock` mode (deterministic, rules-based) so it is runnable anywhere.

Optional:

```bash
export LOG_LEVEL="INFO"
```

### 3) Execute

```bash
python main.py --transaction-id tx_001
```

If `--transaction-id` is not provided, the first transaction in `data/transactions.txt` is used.

## Project Layout

```text
project/
├── agents/
├── mcp/
├── tools/
├── data/
├── main.py
├── requirements.txt
└── README.md
```

