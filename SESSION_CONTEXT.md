# Session context: rce-sentinel context engineering

Record of the working sessions with Claude Code, written 2026-12-03. Covers what was asked, decided, built and what is still open. Owner: Prakhar Khurana.

## 1. Earlier work (complete)

- **Caveman mode.** A response-style skill that makes replies terse. A controlled test (12 questions, Haiku and Sonnet, 48 runs) showed about 50% fewer output tokens and about 45% lower answer cost, with about 90% of key points kept. 3 of 24 caveman answers had a minor error the normal answer avoided, so it is not lossless. Circulation material (PDF and MD) was produced and lives on the Desktop (`caveman-mode.md`). Source data: `docs/ab.json` and `docs/cave_summary.json` in rce-sentinel.

## 2. Context-engineering plan (approved)

The live Claude proxy (`claude_proxy.handle`) only rewrites `model` and appends a caveman skill block. It forwards history untouched, never touches `cache_control`, and has no compaction, rewind, gating, memory recall or per-success cost metering. All eight items were chosen as priority:

| # | Item | Idea |
|---|---|---|
| 0 | Eval harness | Retention judge gates every later phase |
| 1 | Compression | Stub old tool results, fixed slot order, compaction past 70% of window; edits frozen so the cache prefix stays byte-identical |
| 4 | Rewind and gating | PreToolUse hook classifies read, reversible, irreversible; checkpoints via git shadow commits; `cli rewind` restores files and truncates history (VERY IMPORTANT) |
| 2 | Concise by default | Caveman default, auto-off for debug, design, long-output |
| 3 | Progressive disclosure | Skills and MCP schemas in 3 levels, loaded on demand |
| 5 | Loop pruning | Detect repeated calls, stalled turns, exhausted budgets |
| 7 | Routing and metering | Escalate model on failure; cost per successful task |
| 6 | Memory | pgvector optional, session summaries recalled once per session |

**Build order:** 0, 1, 4, 2, 3, 5, 7, 6. One branch per phase, merged only after the retention gate passes. Full plan: `/Users/prakharkhurana/.claude/plans/starry-dancing-crab.md`.

**Retention gate:** pooled kept rate sum(kept x points) / sum(points) >= 0.90 and zero new errors.

## 3. Phase 0 (eval harness): built, reviewed PASS on mocks

Built as 9 modules by 5 parallel builder subagents and checked by one reviewer subagent against the project's established truth. Branch `phase0/retention-eval`.

- `context/registry.py`: transform registry (`register`, `get`, `names`), built-in `baseline`.
- `bench/corpus.py`: loads 12 unique cases from `docs/ab.json`, optional sessions JSON/JSONL, optional DB replay (read-only; no `conversations` table exists yet).
- `memory/store.py`: new `retention_runs` table with insert and list helpers.
- `bench/judge_retention.py`: judge extracts key points of answer A, scores coverage in B, counts new errors. Hardened with a per-call random delimiter, fence neutralising, a dedicated system prompt, strict maths and one retry.
- `bench/retention.py`: `run_pair`, `make_ask`, canary retention for multi-turn, `gate`.
- `cli.py`: `cli retention --baseline normal --variant NAME [--cases N] [--judge] [--model] [--sessions FILE] [--verbose]`. Exit codes: 0 pass, 1 gate fail or errored case, 2 unknown transform, load error or usage error.
- Tests: 22 new tests across six files. Full suite and ruff green when this file was written.

**Cache columns** in the report are provider-reported only. `cache_write` is always 0 because `LLMResult` has no such field.

## 4. Decisions and constraints

- Runs on the Claude Code seat plus local models; OpenRouter is blocked on this machine.
- Transforms are client-side in Phase 0, so no proxy change yet.
- Never run delete or destructive DB commands on a shared test DB.
- Never push a fix without a real, inspected end-to-end output.
- Code comments under 12 words. Caveman reply style active in chat.

## 5. Open items

1. Phase 0 is unmeasured on a live model. The plan's 12 questions plus 5 real sessions gate has not run. Needs a working judge (seat set) and spends real tokens (`--cases 3` for a small run).
2. No real sessions file exists. `sentinel.db` holds no message bodies, so the proxy must record them.
3. Known minor: an unknown `--judge` and an unavailable judge both exit 2.
4. **Hermes Agent as an eval agent.** The installer failed: `git clone` of github.com returned `Connection reset by peer`. Likely a firewall or VPN, similar to the OpenRouter block. Diagnose with `curl -I https://github.com`, `git ls-remote https://github.com/NousResearch/hermes-agent.git HEAD`, `env | grep -i proxy`. Fixes: set `http.version HTTP/1.1`, set a proxy, change network, or download a tarball. If it stays blocked, run Hermes elsewhere and call it via an OpenAI-style API. (Note: `git ls-remote` to this repo's origin worked on 2026-12-03, so github.com is reachable now.)
5. Phases 1 to 7 of the plan, as of 2026-12-25 (they were written for the proxy; the coding harness in section 7 now covers part of them):
   - 1 Compression: covered in the harness (frozen signed checkpoints, `recall`). Not in the proxy.
   - 4 Rewind and gating: covered in the harness (approvals by risk, rewind of conversation and files). What commands did cannot be undone; there are no git shadow commits.
   - 7 Routing: rule-based routing and fallback on failure. No escalation on poor results and no cost per successful task.
   - 2, 3, 5 and 6 (concise by default, skills and MCP, loop pruning, memory across sessions) are not started in the harness. It has a step limit and a spend limit only.
6. The harness has not been run against a live keyed API (Anthropic, OpenAI, Gemini, DeepSeek), only against a strict stub.
7. The retention check on the harness is one run of one synthetic session. It needs several long real sessions and the 0.90 gate.

## 6. Push notes

Pushed with `.gitignore` respected: `.venv`, `node_modules`, caches and `.rce-sentinel/` local state (including `sentinel.db` and session sandboxes) are intentionally excluded, as they hold local data and are regenerable or sensitive.

## 7. Coding harness (2026-12-24)

**Goal, as clarified by the owner:** a universal coding harness in the style of Claude Code or OpenClaw that works with every model, with context packaging built in, so that using several models loses no accuracy and switching adds no delay. It is not a tool for migrating work from one AI to another.

- **Built:** `src/rce_sentinel/harness/`, started with `rce-sentinel app <folder>`. See "Coding harness" in the README.
- **Design rule:** the log is append-only and neutral. Views are derived from it, and the system prompt, tool text and checkpoints never change within a session. This keeps provider caches and thinking blocks valid.
- **Second round (2026-12-25):** the owner asked for four things. (1) Know what is done from what is only claimed, above all when a turn is stopped to switch models. (2) Rules against leaking keys, inside the harness. (3) A basic format other tools can use, to start a standard. (4) Our own testing of model pairs, with suggestions that depend on each user's onboarding answers and daily work. Built as `evidence.py`, `secrets.py`, `docs/spec/live-handoff.md` with `portable/`, and `personal.py` with `switchlab.py`.
- **Format decision:** ATIF v2.0 already covers conversations, so the project adds one extension record to it and does not define a new file format. The namespace is this repository's URL. It can still change before others use it; after that it should not.
- **Bug worth remembering:** a pack made for a 4K-window model was reused for larger models because it fitted, so they read about 2K tokens where 40K were possible. Packs are now shared only between models with similar room.
- **Open:** `switch-test` tasks are too easy to separate Haiku 5.5 from Sonnet 5.6 (20 of 20 runs passed), so harder tasks are needed before the results can rank pairs. The Codex import has not seen a real log. Gemini CLI and Cursor imports are not built.
- **Claude login:** the `seat` provider uses the owner's own `claude` login, for personal use. A product offered to others needs API keys, because Anthropic does not allow third-party products to offer claude.ai login without approval.
