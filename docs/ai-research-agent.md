# ODDS ASSASSIN X AI Research Agent

## Purpose

A scheduled, read-only OpenAI Responses API analyst reviews a strict allowlist
of BTC project source files and produces an evidence-based research memo. It
is designed to act as an additional research voice—not to impersonate or copy
the ChatGPT model running this conversation.

## Enable it

1. Create an OpenAI API key in the OpenAI developer platform.
2. In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**.
3. Name the secret `OPENAI_API_KEY` and paste the key. Never commit the key.
4. Optionally add an Actions variable named `OPENAI_MODEL` to override the
   default model identifier. Model availability and API billing are separate
   from a ChatGPT subscription.
5. Run **Actions → ODDS ASSASSIN X AI BTC Research → Run workflow** once to test.

The workflow is scheduled weekly and can also be manually dispatched. API
usage may incur charges under the OpenAI API account. Set API usage limits and
monitor usage in the developer platform.

## Permissions and limits

- GitHub token has `contents: read` only.
- The agent reads only the explicit file allowlist in
  `agents/odds_research_agent.py`; it does not scan arbitrary files.
- No GitHub write tools, shell execution, code patching, commit, PR, deployment,
  trading, or order-placement capability is provided.
- No exchange or Kalshi credentials are supplied.
- Responses API requests set `store: false`.
- Reports are uploaded as workflow artifacts for 30 days.
- The agent cannot verify live market data or performance unless such evidence
  is explicitly supplied in its bounded context.
- Model recommendations are hypotheses until independently implemented,
  tested, and evaluated on chronological out-of-sample data.

This is the first safe integration stage. A later stage can let the agent
prepare proposed patches on isolated branches, but those changes must pass
tests, static checks, code review, and paper-only safety gates before merging.
Live trading remains disabled.
