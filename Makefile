.PHONY: install dev ingest ingest-hybrid eval eval-retrieval eval-random clean test check-vectors check-llm install-hybrid notebook

install-hybrid:
	pip install -r requirements.txt
	pip install qdrant-client>=1.15.2

ingest-hybrid:
	sed -i 's/enabled: false/enabled: true/' config.yaml
	python scripts/ingest.py
	@echo "Hybrid ingest complete. Run 'make dev' to test."

install:
	pip install -r requirements.txt

dev:
	chainlit run app/chainlit_app.py --port 7860

ingest:
	python scripts/ingest.py

check-vectors:
	python scripts/check_vector_count.py

check-llm:
	python scripts/check_llm_api.py

eval:
	python eval/eval_ragas.py --limit 10

eval-retrieval:
	python eval/eval_retrieval.py

eval-random:
	python eval/eval_random.py

eval-random-rerun:
	python eval/eval_random.py --rerun

eval-random-new:
	python eval/eval_random.py --new

clean:
	rm -rf data/processed/*
	rm -f eval_results.json

notebook:
	jupyter lab notebooks/