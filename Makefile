run-docker-compose:
	uv sync
	docker compose up  --build 
	

run-evals-retriever:
	uv sync
	PYTHONPATH=${PWD}/apps/api:${PWD}/apps/api/src:$$PYTHONPATH:${PWD} uv run --env-file .env python -m evals.eval-retriever # this is linux command i guess 