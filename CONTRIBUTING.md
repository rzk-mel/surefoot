# Contributing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U "pip>=25.1"
pip install -e . --group dev
ruff check . && ruff format --check . && mypy && pytest --cov
```

CI runs the same commands on Python 3.11 to 3.15, plus Windows. macOS runs weekly. A bug fix needs a test that fails
without it. For a new feature, please open an issue first so we can agree on the shape.
