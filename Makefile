# Makefile for ambient-expense-agent

.PHONY: install playground lint test clean generate-traces grade

# Install all project dependencies
install:
	agents-cli install

# Start the local agent playground UI & event-driven Pub/Sub service on port 8080
playground:
	uv run python expense_agent/fast_api_app.py

# Run code formatters and lint checks
lint:
	agents-cli lint --fix

# Run the integration tests
test:
	uv run pytest tests/integration/test_agent.py

# Generate evaluation traces using synthetic scenarios
generate-traces:
	uv run python tests/eval/generate_traces.py

# Grade the generated traces using LLM-as-judge metrics
grade:
	agents-cli eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml

# Clean up build artifacts and caches
clean:
	rm -rf .venv .pytest_cache .ruff_cache build dist *.egg-info

