@echo off
if "%1"=="playground" (
    uv run python expense_agent/fast_api_app.py
) else if "%1"=="install" (
    agents-cli install
) else if "%1"=="lint" (
    agents-cli lint --fix
) else if "%1"=="test" (
    uv run pytest tests/integration/test_agent.py
) else if "%1"=="generate-traces" (
    uv run python tests/eval/generate_traces.py
) else if "%1"=="grade" (
    agents-cli eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml
) else (
    echo Unknown target or usage. Available targets: playground, install, lint, test, generate-traces, grade
)

