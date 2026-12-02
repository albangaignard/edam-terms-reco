#!/bin/sh
# Start the REST API with the project environment (.venv).
# The ontology is set in config.yaml; extra options go to uvicorn (e.g. --port 8081).
cd "$(dirname "$0")" && exec uv run uvicorn api.app:app --port 8080 --reload "$@"
