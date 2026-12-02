#!/bin/sh
# Start the Chainlit web interface with the project environment (.venv).
# The ontology is set in config.yaml; extra options go to chainlit (e.g. --port 8001 -w).
cd "$(dirname "$0")" && exec uv run chainlit run main.py "$@"
