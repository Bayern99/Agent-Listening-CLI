# AGENTS.md

Source of truth is executable: [`pyproject.toml`](pyproject.toml), [`tests/test_rules.py`](tests/test_rules.py), [`src/agent_listening/evidence-1.schema.json`](src/agent_listening/evidence-1.schema.json), and [`docs/architecture.md`](docs/architecture.md).

## Gate

```bash
uv sync --locked
uv run ruff check && uv run ruff format --check
uv run mypy src
uv run lint-imports
uv run pytest -q
```

Behaviour changes also require: `uv build` (wheel < 150 KB), install into a fresh venv, exercise the CLI on real audio, and keep `mutmut` on `src/agent_listening/evidence.py` ≥ 80%.

## Rules

- Single CLI (`agent-listening`), single schema (`evidence-1.schema.json`), single Skill (`.agents/skills/agent-listening/SKILL.md`). Bump schema version and update SC Agent IDE `check-analysis.mjs` together if the contract changes.
- Fix designs, never relax `lint-imports` or `tests/test_rules.py`. Runtime deps stay `numpy` + `soundfile` only; no Western key/meter/12-TET schema fields.
- Judge perception claims only via `eval/` ground truth (recipes/original sources, audio in `$AGENT_LISTENING_EVAL_DIR` outside git), never by the listening model. Lock `eval/thresholds.json` before holdout.
- Comments carry only protocol, math, licensing, or platform facts.
- Issues/PRs: `Bayern99/Agent-Listening-CLI` (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`).
