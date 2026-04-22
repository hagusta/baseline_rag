.PHONY: install dev ingest eval clean test

install:
	pip install -r requirements.txt

dev:
	chainlit run app/chainlit_app.py --port 7860

ingest:
	python scripts/ingest.py

eval:
	python eval/eval_ragas.py --limit 10

clean:
	rm -rf data/processed/*
	rm -f eval_results.json