VENV    := .venv
BIN     := $(VENV)/bin
DEMODIR := artifacts/demo

.PHONY: install lint type test check demo run clean

install:
	uv venv --python 3.12 $(VENV)
	uv pip install -e ".[dev]" -p $(VENV)

lint:
	$(BIN)/ruff check .

type:
	$(BIN)/mypy src

test:
	$(BIN)/pytest -q

check: lint type test

## Offline end-to-end run against the bundled Meridian Industrial Corp fixtures.
demo:
	rm -rf $(DEMODIR)
	$(BIN)/sfa fetch  --ticker MRID --year 2024 --source fixtures --data-dir $(DEMODIR)
	$(BIN)/sfa fetch  --ticker MRID --year 2025 --source fixtures --data-dir $(DEMODIR)
	$(BIN)/sfa parse  --ticker MRID --year 2024 --data-dir $(DEMODIR)
	$(BIN)/sfa parse  --ticker MRID --year 2025 --data-dir $(DEMODIR)
	$(BIN)/sfa diff   --ticker MRID --prior 2024 --current 2025 --data-dir $(DEMODIR)
	$(BIN)/sfa report --ticker MRID --prior 2024 --current 2025 --data-dir $(DEMODIR) \
		--out $(DEMODIR)/reports
	@echo "--- demo artifacts ---"
	@ls $(DEMODIR)/reports

run:
	$(BIN)/sfa serve --host 127.0.0.1 --port 8000 --data-dir $(DEMODIR)

clean:
	rm -rf $(VENV) artifacts .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
