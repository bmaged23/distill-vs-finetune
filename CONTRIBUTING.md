# Contributing

Thanks for your interest.

## Before you start

Open an issue to describe the change, especially for anything that affects the
experiments or how they are compared.

## Checks

Run these from the project folder. They need [uv](https://docs.astral.sh/uv/).

```bash
uvx ruff@0.17.6 check .
uvx ruff@0.17.6 format --check .
uv run --no-project --python 3.12 --with pytest==9.2.0 --with pyyaml==6.0.4 python -m pytest -q
```

## Rules

- Add or update tests with code changes. Tests use made-up data only.
- Never commit API keys, tokens, datasets or model weights.
- Never use the test split for training, tuning or choosing a model.
- Note user-visible changes in `CHANGELOG.md`.
