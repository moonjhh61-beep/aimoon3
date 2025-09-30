# Repository Guidelines

## Project Structure & Module Organization
- `src/` holds the Python packages for each agency: `head_agency`, `research_agency`, `backtest_agency`, `backtest_runner_agency`, `research_runner_agency`, and `research_summary_agency`. Reuse existing modules rather than duplicating logic across agencies. `research_runner_agency` defaults to Grok (xAI) via `head_agency.grok_client`.
- `prompts/` contains the system prompt templates consumed by each CLI entry point. Update these files in tandem with code that references them.
- `binance_futures_data/` stores local parquet assets accessed via `head_agency.execution.load_dataset`. Never commit raw data dumps.
- Virtual environment artefacts live in `.venv/` and must stay untracked; rely on `pyproject.toml` for dependency definitions.

## Build, Test, and Development Commands
- `python -m venv .venv && .venv/bin/pip install -e .` bootstraps a fresh editable install.
- `.venv/bin/head-agency "<message>"` runs the main orchestration CLI once with the configured prompts.
- `.venv/bin/research-runner-agency --prompt prompts/research_runner_agency_prompt.txt` lets you iterate on runner prompts without touching the head workflow.

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indentation and snake_case for variables, functions, and modules.
- Shared utilities belong in `head_agency` and should expose clear `__all__` lists.
- Keep prompt templates concise and annotated with comments only when behaviour depends on the template text.

## Testing Guidelines
- Automated tests are not yet wired. For now, add targeted smoke scripts under `scripts/` or run agency CLIs against canned prompts to validate changes.
- When introducing tests, use `pytest` and place them under `tests/` mirroring the package layout (`tests/head_agency/test_execution.py`, etc.).

## Commit & Pull Request Guidelines
- Use descriptive, imperative commit subjects (e.g., `Improve runner serialization`), mirroring the existing history.
- Each PR should include: a summary of behaviour changes, affected prompts/config files, and manual verification notes (CLI commands or sample outputs). Attach logs or screenshots when modifying agency workflows.

## Security & Configuration Tips
- Secrets must reside in `secrets/` (git-ignored). Reference them via environment variables or the provided key-reader helpers; never hard-code API tokens.
- When adding new data loaders, validate paths against `binance_futures_data/processed` and guard against missing parquet files to keep executions deterministic.
