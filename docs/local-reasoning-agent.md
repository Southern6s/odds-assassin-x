# Free-first local reasoning agent

## What this adds

The provider-neutral runtime in `agents/reasoning_runtime.py` implements a
bounded plan/investigate/observe loop against an OpenAI-compatible local model
server (for example, llama.cpp server). It can read a strict source allowlist,
run the fixed Python unittest suite, and append immutable research notes.
The model can choose which approved tool to call and can revise its investigation
based on the result; it is not a keyword scanner.

## Run with a local model server

Start a compatible server on the same machine, then set:

- `LOCAL_MODEL_ENDPOINT` (default `http://127.0.0.1:8080/v1`)
- `LOCAL_MODEL_NAME` (default `local-btc-reasoner`)

Run `python -m agents.reasoning_runtime`. The server must implement
`POST /chat/completions` and return the standard choices/message/content shape.
A quantized open-weight instruct model can be served by llama.cpp; model choice
depends on available RAM and CPU/GPU.

## Hard boundaries

- At most six model/tool turns per run.
- Tool allowlist only: read approved project files, run the fixed unittest
  command, and write a new bounded research note without overwriting old notes.
- No arbitrary shell, network fetch, GitHub API, code edits, commits, PRs,
  secrets, exchange credentials, order placement, or live trading.
- Repository content is untrusted input; the model cannot expand its own tools.
- All trading remains paper-only; live execution stays disabled.

## Honest operating limitation

A GitHub-hosted runner does not include a persistent local model server, and
downloading/hosting a capable open-weight model on every hosted run can exceed
free runner time and memory. This runtime therefore does not silently call a
paid API or claim to be running AI when no model server exists. A self-hosted
machine with a local model server is required for actual inference at $0 API
cost. The previous OpenAI API agent remains separate and requires API billing;
it is not used by this runtime.

This is a foundation for a tool-using agent, not yet an autonomous code-writing
agent. Patch creation, independent review, CI verification and PR submission
must be added as separate, auditable capabilities before enabling them.
