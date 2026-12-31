# Milk

Milk (formerly `dsh-token-stats`) is a DeepSeek Harness bundle that registers
one Host tool, `token_stats`, so the model can read token accounting and
generation-speed statistics for its own session.

## What the model gets

One call returns:

- **Totals** — input, output, reasoning, cache-read, and cache-write tokens,
  plus the provider-reported total; model-call, assistant-message,
  failed-attempt, turn, and step counts.
- **Speed** — output tokens per second across the whole streaming decode
  window, average time to first token (step start → first stream chunk), and
  the total decode time behind them.
- **Recent turns** — a per-turn breakdown (tokens, calls, tok/s, TTFT) for the
  most recent turns; the `turns` parameter selects how many (1–20, default 5).
- **Route context** — session id, creation time, elapsed wall time, and the
  provider/model of the newest request route when known.

## How it works

Every call folds the committed session log (`assistant/message` usage and
embedded stream timings, `assistant/attempt`, `step/start`, `turn/start`) on
demand. Nothing is cached, so resumed, forked, and replayed sessions stay
correct, and unloading the plugin removes the tool with its registration.

## Limits

- Statistics cover the current session's own events only; subagents and other
  sessions are not included.
- Token counts appear only when the provider adapter reported usage for a
  call; timing facts appear only when the stream recorded them. Unmeasurable
  values are reported as `null` or omitted rather than guessed.
- Time to first token is measured from the `step/start` log event, so it
  includes any pre-request work in the step.
- No model calls are made; the tool is pure log arithmetic.

## Install

Install this directory as a local bundle (Plugins → Add plugin), or with the
Harness plugin manager. Tested against DeepSeek Harness 0.3.0-rc.2 and 0.4.1-alpha.1.
