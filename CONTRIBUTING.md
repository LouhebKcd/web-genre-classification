# Contributing

This repository started as a research workspace, so the main contribution goal is to keep experiments reproducible while making the code easier to read and rerun.

## Ground rules

- Keep raw datasets and generated artifacts out of Git. The repository is configured to ignore `outputs/`, local virtual environments, and raw HTML dumps.
- Prefer small, reviewable changes that preserve experimental behavior.
- Document any change that affects preprocessing, feature definitions, splitting strategy, or reported metrics.

## Recommended workflow

1. Create or activate a Python environment.
2. Install the classical stack with `pip install -r requirements.txt`.
3. Install `requirements-dl.txt` only if you need MarkupLM or GNN experiments.
4. Run the lightweight smoke check before opening a PR:

```bash
python -m compileall features models tools
```

## Coding style

- Add short docstrings and comments when a block is not obvious.
- Keep command-line scripts self-contained and explicit about inputs/outputs.
- When adding a new experiment, write outputs to a new subfolder instead of overwriting an existing run.

## Pull requests

- Summarize the research or engineering goal.
- List the commands used to validate the change.
- Mention whether reported metrics were recomputed or only existing outputs were reorganized.
