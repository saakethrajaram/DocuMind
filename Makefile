.PHONY: install download index serve test lint eval ablate ci-eval
install:
	pip install -e ".[ml,api,agent,dev]"
download:
	python -m documind.ingestion.download --tickers AAPL MSFT NVDA AMZN GOOGL META TSLA JPM
index:
	python -m documind.ingestion.index
serve:
	uvicorn documind.api.main:app --reload --port 8000
test:
	pytest --cov=documind -q
lint:
	ruff check . && ruff format --check .
eval:
	python -m documind.evaluation.run_eval --config hybrid+rerank --generate --out eval/results/latest.json
ablate:
	python -m documind.evaluation.run_eval --config all --out eval/results/ablation.json
ci-eval:
	python -m documind.evaluation.run_eval --config bm25 --chunks eval/fixtures/chunks.jsonl --golden eval/fixtures/golden_mini.jsonl --out eval/results/ci.json
	python -m documind.evaluation.check_regression eval/results/ci.json eval/thresholds.json
