# py-lab

Experimental data science repository for the **Operations AI Copilot** project.

## Purpose

`py-lab` is the experimentation space where hypotheses are tested and technical decisions are made using **evidence-based analysis** before moving changes into the production backend.

In this project, the main area of interest is the **ticket classifier**:

- Evaluate embedding-based semantic classification.
- Compare and validate KNN behavior with Leave-One-Out evaluation.
- Justify why the ML layer predicts only `label_type` and `confidence`.
- Export reproducible artifacts consumed by `backend/models/classifier/`.

## Structure

- `notebooks/`: experimental notebooks, mainly `00-ticket_classifier.ipynb`.
- `src/config/settings.py`: paths, environment, and experiment constants.
- `data/`: local data workspace for lab runs.
- `pyproject.toml`: Python project metadata and dependencies.
- `ruff.toml`: lint and formatting rules.
- `env.example`: baseline environment variables for local execution.

## Typical uv Workflow

1. Install dependencies:

```bash
uv sync
```

2. Configure environment variables:

```bash
cp env.example .env
# fill Azure OpenAI credentials and any required local values
```

3. Run notebooks (recommended):

```bash
uv run jupyter lab
```

4. Lint and format checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

## Relationship With backend

`py-lab` does not expose APIs and does not run the full agent workflow. Its role is to produce and justify modeling decisions.

Once validated, decisions are integrated into `backend/`, for example:

- KNN classifier implementation in `backend/app/application/services/classifier.py`
- exported artifacts in `backend/models/classifier/`

## Note

This repository prioritizes experimental traceability: each relevant change should be backed by reproducible notebook results and an exported artifact when applicable.