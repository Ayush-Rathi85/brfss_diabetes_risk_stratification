.PHONY: run api test clean

run:
	python src/pipeline.py

api:
	uvicorn src.ehr_scoring_api:app --host 0.0.0.0 --port 8000

test:
	python -m pytest tests -q

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('*') if p.is_dir() and p.name in {'__pycache__', '.pytest_cache', '.ipynb_checkpoints'}]"
