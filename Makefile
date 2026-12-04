install:
	pip install -e ".[all]"

seed:
	python -m insightpilot.seed

test:
	pytest -q

eval:
	python evals/run_evals.py

lint:
	ruff check src tests evals

api:
	uvicorn insightpilot.api:app --reload

mcp:
	python -m insightpilot.mcp_server

demo:
	insightpilot ask "What was revenue in FY2026 according to the fiscal calendar?" -v

diagrams:
	for f in docs/diagrams/*.mmd; do npx -y @mermaid-js/mermaid-cli -i $$f -o $${f%.mmd}.png -b white -s 2; done

.PHONY: install seed test eval lint api mcp demo diagrams
