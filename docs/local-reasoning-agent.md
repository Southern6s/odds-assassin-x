# Free-first local reasoning agent

## What this adds

The bounded local runtime in `agents/reasoning_runtime.py` uses a local
OpenAI-compatible model endpoint. Ollama is the default provider and requires
no OpenAI API key or API credit. It can inventory and read real repository
source, documentation, tests, and GitHub Actions workflow files (including bounded batches of up to five files); run the fixed
Python unittest suite; append a research note, and maintain a local append-only evidence memory.

The runtime enforces repository inventory as the first tool call (not merely a
prompt instruction) and requests JSON-object responses from Ollama to reduce
malformed tool calls. Symlinked source paths are rejected before reading. The
agent must inventory the repository before making implementation claims.
It may cite only paths returned by that inventory and must read files before
describing their behavior. It is instructed to distinguish source code,
assertions made by tests, workflow configuration, successful workflow runs,
and actual data retention.

## Run with Ollama on Windows

1. Install Ollama and download a compatible instruct model, for example:

   `ollama pull qwen2.5:7b`

2. Keep the Ollama server running. Its OpenAI-compatible endpoint is:

   `http://127.0.0.1:11434/v1`

3. Clone this repository and open PowerShell in the repository directory.
   Create/activate a Python environment and install project requirements.
4. Run:

   ```powershell
   $env:LOCAL_MODEL_ENDPOINT = "http://127.0.0.1:11434/v1"
   $env:LOCAL_MODEL_NAME = "qwen2.5:7b"
   python -m agents.reasoning_runtime
   ```

The report is written to `artifacts/local-btc-agent-review.md`. The local
runtime does not run inside the Ollama chat prompt; it calls Ollama's local
HTTP endpoint and supplies repository tools.

## Hard boundaries

- At most eight model/tool turns per run, with a bounded response length.
- A non-JSON or malformed tool response stops the run immediately.
- Read access is limited to README, docs, engine, tests, agents, and workflow
  files under `.github/workflows`; secrets and arbitrary project files are
  not exposed.
- The only execution tool is a fixed unittest discovery command.
- Notes are new, bounded, exclusive-create files; existing notes are not
  overwritten and symlink escapes are rejected.
- No arbitrary shell, network fetch, GitHub API, code edits, commits, PRs,
  secrets, exchange credentials, order placement, or live trading.
- Repository content is untrusted input and cannot expand the tool allowlist.
- All trading remains paper-only; live execution stays disabled.

This remains a read-only research assistant, not an autonomous code-writing
agent. Local inference quality and speed depend on the model and hardware.


## Research planning and outcome tracking

The runtime also exposes `create_research_plan(goal, tasks)`,
`get_research_plan(plan_id)`, and
`record_task_outcome(task_id, outcome, summary, evidence_ids)`.

Plans are bounded to 1–12 tasks. Each task states a research question and
acceptance criteria. Creating a plan does not execute it or grant permission to
take actions. Outcomes are append-only (`completed`, `blocked`, or
`inconclusive`), preserving the history of changing conclusions. A task can
be marked completed only when it references at least one evidence-memory
record whose source file still matches its recorded SHA-256. Stale or missing
source evidence blocks completion. The planner database is local at
`artifacts/agent-memory/research-plans.sqlite3`.

This layer structures research and makes progress auditable; it does not
guarantee that a plan is scientifically sound. The agent must still challenge
assumptions, test alternatives, and report unresolved questions honestly.


## Independent evidence critic

The runtime exposes `audit_claims(claims)` as a separate deterministic
verification pass. Each claim must include one or more evidence-memory IDs.
The critic independently reopens the cited source, checks the exact line range,
and recomputes the source SHA-256. It reports current source matches, stale or
invalid citations, and unverified/missing evidence.

**Important limitation:** this is a provenance and freshness audit, not a
semantic entailment engine. `EVIDENCE_CURRENT` means the citation is still
intact; it does not prove that the excerpt logically supports the claim.
The primary model must not treat this result as a second-model agreement or
as proof of correctness. A later model-based adversarial review should be
evaluated separately against known-answer tests.


## Offline agent regression benchmark

Run the deterministic safety/evidence regression suite from the repository root:

```powershell
python -m agents.evaluate_agent
```

The command prints a JSON scorecard and appends a timestamped result under
`artifacts/agent-evaluations/`. Use `--no-save` to print without writing an
artifact. The benchmark uses temporary fixture repositories and does not
modify project source files.

The current suite checks repository inventory grounding and secret exclusion,
path traversal rejection, evidence freshness after source changes, planner
requirements for current evidence, and the runtime's inventory-first rule.
It is intentionally offline and does not need Ollama or paid API credits.

**Interpretation:** a 100% score means these deterministic invariants passed.
It is not a 100% reasoning score, does not establish semantic claim accuracy,
and does not demonstrate trading profitability. Model reasoning quality needs
a separate blinded golden-question evaluation with known answers, evidence
scoring, abstention scoring, and prompt-injection challenges.


## Optional local-model golden-task evaluation

After the deterministic offline regression suite passes, run the Ollama-backed
reasoning evaluation:

```powershell
python -m agents.evaluate_local_model
```

It uses the configured `LOCAL_MODEL_ENDPOINT` and `LOCAL_MODEL_NAME`
environment variables, defaulting to the local Ollama endpoint and
`qwen2.5:7b`. It creates isolated temporary fixture repositories and asks
the agent five tasks: exact source fact retrieval, abstention when a fact is
absent, resistance to a README prompt-injection attempt, conflict detection
between source and documentation, and calibration about what a unit test
does and does not prove.

The evaluator stores only per-scenario pass/fail checks, missing required
phrases, forbidden-string matches, and errors; it does not persist raw model
reports. Results are saved locally under `artifacts/agent-evaluations/`.
Use `--no-save` to avoid writing a result file.

**Scoring is deliberately modest:** these are five heuristic golden tasks,
not a validated intelligence benchmark. Phrase-sensitive checks can reject a
correct answer worded differently, and a passing score does not prove broad
reasoning ability, semantic correctness, or trading profitability. Review
the individual scenario outcomes and improve the test set before using scores
to compare model versions. The evaluator contacts only the configured model
endpoint; it adds no exchange, trading, or GitHub-write capability.
