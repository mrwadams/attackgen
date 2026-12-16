# AGENTS.md

AttackGen generates incident-response scenarios from MITRE ATT&CK and ATLAS with LLMs. It is a Streamlit app (`00_👋_Welcome.py` plus `pages/`) and an MCP server (`mcp_server.py`), both built on `core/`.

## Where things live

- `core/`: the application layer. Each module's docstring describes what it owns, so read that before changing a module. Put new module behaviour there, not in this file.
- `core/llm.py`: the only place that calls a provider. Pages and the MCP server go through `call_llm` / `call_llm_stream`.
- `core/models.py`: the provider and model registry. Adding a model is a one-file change.
- `core/prompts.py`: every scenario prompt. Pages 1–3 and the MCP server share these builders.
- `core/scenario_page.py`: the lifecycle coordinator behind pages 1–3.
- `GLOSSARY.md`: domain terms (Result, Handoff, and others).
- `data/ai_insider_threats.py`: the AI insider threat model used by page 3 and the MCP server.
- `skills/attackgen-tabletop/`: an Agent Skill that drives the MCP tools.
- `scripts/`: data refresh for `data/groups*.json` and `data/atlas-case-studies.json`.

## Commands

```bash
pip install -r requirements-dev.txt   # runtime deps come from pyproject.toml
pytest                                # all of tests/, no flags needed
streamlit run 00_👋_Welcome.py
python -m mcp_server                  # MCP over stdio
ruff check .                          # lint, also a CI job and a pre-commit hook
```

A worktree has no virtualenv of its own. Run tests there with the main checkout's interpreter: `../attackgen/.venv/bin/python -m pytest`. `pythonpath = ["."]` puts the worktree's code first, ahead of the editable install.

The browser checks (`pytest -m browser`) skip themselves when Playwright or Chromium is missing. Run them locally with `ATTACKGEN_REQUIRE_BROWSER=1`, as CI does, so a broken setup fails instead of reporting `7 skipped`.

## Gotchas

- New Anthropic models: set `supports_temperature=False` in `core/models.py` unless you have checked the model accepts one. Claude 4.7 and later return a 400.
- `LANGCHAIN_API_KEY` goes in `.streamlit/secrets.toml`, not `.env`. That one setting enables both tracing and the feedback widget.
- Keep the Page 1/2 prompt section headings in `core/prompts.py` (`TABLETOP_SECTIONS_REQUEST`) aligned with `core/summary.py`'s `_QUICK_LINK_KEYWORDS` so facilitator quick links stay populated across providers; `tests/test_prompts.py` verifies that contract.
- `skills/attackgen-tabletop/` describes the AI-insider prompt and templates in prose. When you change `data/ai_insider_threats.py` or the AI-insider prompt's sections in `core/prompts.py`, update `SKILL.md` and `references/ai-insider-format.md` to match.

## Releasing

Bump `version` in `pyproject.toml` and merge it first, then push a three-part tag (`git tag vX.Y.Z && git push origin vX.Y.Z`). `release.yml` fails if the tag and the packaged version differ.
