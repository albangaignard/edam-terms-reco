# EDAM-Terms-Reco

## Overview
EDAM-Terms-Reco is a tool designed to assist researchers and developers in identifying and recommending relevant [EDAM ontology](http://edamontology.org) terms for bioinformatics resources, workflows, and datasets. The project aims to improve metadata annotation and interoperability in the life sciences. 

This is an early prototype and a work in progress. The tool has not been yet validated against any ground truth. 

## Features
- Automatic recommendation of EDAM ontology terms based on input data or descriptions
- User-friendly web interface for manual term selection and review
- REST API exposing the four recommendation strategies

### Demo 
The following screenshot showcase how relevant EDAM ontology terms can be suggested based on a textual desciprition provided by the BWA tool man page. A small transformer model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) is used to compute the top-10 closests ontology classes, logical reasoning on the ontology hierarchy is used to count the number of more specific terms. This indicates here that the "Sequencing" term could be replaced by more specific terms.  
![](edam-terms-reco-demo.png)

Here is a more advanced scenario powered by an LLM (qwen3-32b):  
![](demo.gif)

## Installation

### Prerequisites
- Python 3.12+
- pip, uv

### Steps
1. Clone the repository:
    ```bash
    git clone https://github.com/yourusername/edam-terms-reco.git
    cd edam-terms-reco
    ```
2. Create the virtual environment (`.venv`) and install the dependencies declared in `pyproject.toml`:
    ```bash
    uv sync
    source .venv/bin/activate
    ```
3. Configure the LLM: choose a profile in `config.yaml` (`active_profile`) and put the matching API key in a `.env` file at the project root (or export it in your shell):
    ```bash
    GROQ_API_KEY=...
    ALBERT_API_KEY=...
    ```

## Usage

The web interface and the REST API are two independent applications sharing the same embedding index (`chroma_data/`); the launch scripts run them with `uv run`, i.e. in the project's `.venv`.
The index is built on the first launch (a few minutes) and rebuilt automatically when the ontology changes, so start one application and wait until it is ready before starting the other.

### Choosing the ontology
The EDAM ontology (OWL, RDF/XML) to index and query is set by the `ontology` entry of `config.yaml`, relative to the project folder:
```yaml
ontology: data/EDAM-bioimaging-1.0alpha-pre-pre-release.owl   # or data/EDAM_1.25.owl
```

### Web Interface (Chainlit)
```bash
./start_gui.sh            # = uv run chainlit run main.py
```
Open your browser at `http://localhost:8000`, pick a strategy (chat profile V1 to V4) and the LLM in the settings panel.

### REST API (FastAPI)
```bash
./start_api.sh            # = uv run uvicorn api.app:app --port 8080 --reload
```
Interactive documentation is served at `http://localhost:8080/docs`. 

Check that the server is up and which LLM it uses:
```bash
curl localhost:8080/health
```

| Route | Strategy |
|---|---|
| `POST /strategies/v1` | Embedding search over all EDAM classes |
| `POST /strategies/v2` | LLM-generated tags + embedding search per EDAM category |
| `POST /strategies/v3` | Same as V2, the LLM also returns the supporting text excerpt |
| `POST /strategies/v4` | LLM-generated tags, top-1 EDAM class per generated tag |
| `GET /health` | Status and LLM in use |

```bash
curl -X POST localhost:8080/strategies/v4 -H 'content-type: application/json' \
     -d '{"text": "Multiple sequence alignment of protein sequences"}'
```

## Tests
```bash
./run_tests.sh                                   # = uv run pytest
uv run pytest tests/test_api.py -v               # one file, verbose
```

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
