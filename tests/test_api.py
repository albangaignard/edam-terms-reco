import asyncio

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.schemas import dataframe_to_terms
from conftest import EMPTY_GENERATED, FakeIndex, fake_llm, fenced

RESPONSE_KEYS = {
    "strategy",
    "llm",
    "generated_terms",
    "topics",
    "operations",
    "data",
    "formats",
    "merged",
    "stats",
}
NO_ENV_FILE = "/nonexistent/.env"
TEXT = {"text": "multiple sequence alignment of protein sequences"}


def client(**kwargs):
    kwargs.setdefault("index", FakeIndex())
    kwargs.setdefault("llm", fake_llm())
    kwargs.setdefault("env_file", NO_ENV_FILE)  # never read the developer's real .env in tests
    return TestClient(create_app(**kwargs))


def test_v1_shape():
    with client() as c:
        r = c.post("/strategies/v1", json=TEXT)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == RESPONSE_KEYS
    assert body["strategy"] == "v1"
    assert body["llm"] is None
    assert body["generated_terms"] is None
    assert len(body["merged"]) == 1
    assert body["topics"] == []
    assert body["merged"][0] == {
        "class_id": "http://edamontology.org/operation_0292",
        "label": "Sequence alignment",
        "similarity": 0.8,
        "child_terms": 3,
        "generated_term": None,
    }
    assert body["stats"] == {"mean_similarity": 0.8, "mean_child_terms": 3.0}


@pytest.mark.parametrize("strategy", ["v2", "v3", "v4"])
def test_v2_v3_v4_same_shape(strategy):
    with client() as c:
        r = c.post(f"/strategies/{strategy}", json=TEXT)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == RESPONSE_KEYS
    assert body["strategy"] == strategy
    assert body["llm"] == {"profile": "p", "provider": "fake", "model": "m"}
    assert body["generated_terms"]["topic"]
    assert len(body["topics"]) == 1
    assert len(body["merged"]) == 3


def test_v4_fills_generated_term():
    with client() as c:
        body = c.post("/strategies/v4", json=TEXT).json()
    assert body["topics"][0]["generated_term"] == "Genomics"


def test_empty_text_422():
    with client() as c:
        assert c.post("/strategies/v1", json={"text": ""}).status_code == 422
        assert c.post("/strategies/v1", json={}).status_code == 422


def test_unknown_strategy_422():
    with client() as c:
        assert c.post("/strategies/v9", json=TEXT).status_code == 422


def test_timeout_504(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0.1")

    async def slow(_):
        await asyncio.sleep(2)
        return fenced(EMPTY_GENERATED)

    with client(llm=fake_llm(func=slow)) as c:
        r = c.post("/strategies/v4", json=TEXT)
    assert r.status_code == 504
    assert r.json()["detail"] == "LLM call timed out after 0.1s"


def test_bad_llm_json_502():
    with client(llm=fake_llm(answer="nope")) as c:
        r = c.post("/strategies/v2", json=TEXT)
    assert r.status_code == 502
    assert "not valid JSON" in r.json()["detail"]


def test_provider_error_502():
    def boom(_):
        raise RuntimeError("401 invalid api key")

    with client(llm=fake_llm(func=boom)) as c:
        r = c.post("/strategies/v3", json=TEXT)
    assert r.status_code == 502
    assert "401 invalid api key" in r.json()["detail"]


def test_llm_routes_return_503_when_llm_unavailable():
    with TestClient(create_app(index=FakeIndex(), llm=None, load_llm=False, env_file=NO_ENV_FILE)) as c:
        assert c.post("/strategies/v1", json=TEXT).status_code == 200
        r = c.post("/strategies/v2", json=TEXT)
    assert r.status_code == 503
    assert r.json()["detail"].startswith("LLM not configured")


def test_llm_load_failure_keeps_api_up(monkeypatch):
    import api.app as app_module

    def fail():
        raise EnvironmentError("GROQ_API_KEY environment variable is not set.")

    monkeypatch.setattr(app_module, "load_llm_handle", fail)
    with TestClient(create_app(index=FakeIndex(), env_file=NO_ENV_FILE)) as c:
        assert c.get("/health").json()["llm"] is None
        r = c.post("/strategies/v4", json=TEXT)
    assert r.status_code == 503
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_empty_result_has_null_stats():
    with client(llm=fake_llm(answer=fenced(EMPTY_GENERATED))) as c:
        body = c.post("/strategies/v4", json=TEXT).json()
    assert body["merged"] == []
    assert body["stats"] is None


def test_term_serialization_casts_types():
    df = pd.DataFrame(
        {
            "Preferred Label": ["A", "B"],
            "Similarity": [np.float32(0.5), np.float64(0.25)],
            "child_terms": [3.0, float("nan")],
            "Class ID": ["id_a", "id_b"],
        }
    )
    terms = dataframe_to_terms(df)
    assert terms[0].child_terms == 3 and isinstance(terms[0].child_terms, int)
    assert terms[1].child_terms is None
    assert terms[0].similarity == 0.5
    assert terms[0].generated_term is None


def test_health():
    with client() as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "llm": {"profile": "p", "provider": "fake", "model": "m"}}


def test_invalid_timeout_env_does_not_break_routes(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "abc")
    with client() as c:
        assert c.post("/strategies/v1", json=TEXT).status_code == 200
        assert c.post("/strategies/v4", json=TEXT).status_code == 200


def test_env_file_is_loaded_at_startup(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("EDAM_API_TEST_VAR=from-dotenv\n")
    monkeypatch.delenv("EDAM_API_TEST_VAR", raising=False)
    with client(env_file=env_file):
        import os

        assert os.environ.get("EDAM_API_TEST_VAR") == "from-dotenv"
    monkeypatch.delenv("EDAM_API_TEST_VAR", raising=False)
