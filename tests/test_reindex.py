import hashlib
import os

import chromadb
import numpy as np
import pandas as pd
import pytest

from edam_core import ensure_collection, file_sha256


class FakeEncoder:
    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return np.array([[1.0, float(i), 0.5] for i in range(len(texts))])


def classes(*labels):
    return pd.DataFrame(
        {
            "Class ID": [f"http://edamontology.org/operation_{i}" for i in range(len(labels))],
            "Preferred Label": list(labels),
            "Synonyms": [""] * len(labels),
            "Definitions": ["d"] * len(labels),
            "full_desc": [f"{label} description" for label in labels],
        }
    )


@pytest.fixture
def client(tmp_path):
    return chromadb.PersistentClient(path=str(tmp_path / "chroma"))


def labels(collection):
    return sorted(m["preferred_label"] for m in collection.get()["metadatas"])


def test_file_sha256(tmp_path):
    path = tmp_path / "onto.owl"
    path.write_bytes(b"<rdf/>")
    assert file_sha256(path) == hashlib.sha256(b"<rdf/>").hexdigest()


def test_builds_collection_with_ontology_hash(client):
    collection = ensure_collection(client, "edam_all", classes("A", "B"), FakeEncoder(), "h1")
    assert collection.count() == 2
    assert collection.metadata["ontology_sha256"] == "h1"
    assert collection.metadata["hnsw:space"] == "cosine"


def test_reuses_collection_when_hash_matches(client):
    ensure_collection(client, "edam_all", classes("A", "B"), FakeEncoder(), "h1")
    encoder = FakeEncoder()
    collection = ensure_collection(client, "edam_all", classes("A", "B"), encoder, "h1")
    assert encoder.calls == 0  # nothing re-encoded
    assert labels(collection) == ["A", "B"]


def test_rebuilds_collection_when_ontology_changes(client):
    ensure_collection(client, "edam_all", classes("A", "B"), FakeEncoder(), "h1")
    collection = ensure_collection(client, "edam_all", classes("X", "Y", "Z"), FakeEncoder(), "h2")
    assert collection.metadata["ontology_sha256"] == "h2"
    assert labels(collection) == ["X", "Y", "Z"]
    assert labels(client.get_collection("edam_all")) == ["X", "Y", "Z"]


def test_rebuilds_collection_built_before_hashing(client):
    # index built by the previous code: no ontology hash in the metadata
    old = client.create_collection("edam_all", metadata={"hnsw:space": "cosine"})
    old.add(ids=["0"], embeddings=[[1.0, 0.0, 0.0]], documents=["old"], metadatas=[{"preferred_label": "old"}])
    collection = ensure_collection(client, "edam_all", classes("A", "B"), FakeEncoder(), "h1")
    assert labels(collection) == ["A", "B"]


def test_rebuilds_incomplete_collection(client):
    # same hash but an interrupted build left fewer vectors than classes
    partial = client.create_collection("edam_all", metadata={"hnsw:space": "cosine", "ontology_sha256": "h1"})
    partial.add(ids=["0"], embeddings=[[1.0, 0.0, 0.0]], documents=["A"], metadatas=[{"preferred_label": "A"}])
    collection = ensure_collection(client, "edam_all", classes("A", "B"), FakeEncoder(), "h1")
    assert collection.count() == 2


def test_normalizes_vectors_when_asked(client):
    collection = ensure_collection(client, "edam_topic", classes("A", "B"), FakeEncoder(), "h1", normalize=True)
    vectors = np.array(collection.get(include=["embeddings"])["embeddings"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def write_config(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_resolve_owl_path_explicit_wins(monkeypatch, tmp_path):
    from edam_core import resolve_owl_path

    monkeypatch.setenv("EDAM_OWL_PATH", "data/env.owl")
    config = write_config(tmp_path, "ontology: data/config.owl\n")
    assert resolve_owl_path("data/explicit.owl", config_path=config) == "data/explicit.owl"


def test_resolve_owl_path_env_overrides_config(monkeypatch, tmp_path):
    from edam_core import resolve_owl_path

    monkeypatch.setenv("EDAM_OWL_PATH", "data/env.owl")
    config = write_config(tmp_path, "ontology: data/config.owl\n")
    assert resolve_owl_path(config_path=config) == "data/env.owl"


def test_resolve_owl_path_from_config_relative_to_config_dir(monkeypatch, tmp_path):
    from edam_core import resolve_owl_path

    monkeypatch.delenv("EDAM_OWL_PATH", raising=False)
    config = write_config(tmp_path, "ontology: data/config.owl\nactive_profile: x\n")
    assert resolve_owl_path(config_path=config) == str(tmp_path / "data" / "config.owl")


def test_resolve_owl_path_absolute_path_in_config(monkeypatch, tmp_path):
    from edam_core import resolve_owl_path

    monkeypatch.delenv("EDAM_OWL_PATH", raising=False)
    config = write_config(tmp_path, "ontology: /somewhere/onto.owl\n")
    assert resolve_owl_path(config_path=config) == "/somewhere/onto.owl"


def test_resolve_owl_path_missing_in_config(monkeypatch, tmp_path):
    from edam_core import resolve_owl_path

    monkeypatch.delenv("EDAM_OWL_PATH", raising=False)
    config = write_config(tmp_path, "active_profile: x\n")
    with pytest.raises(ValueError, match="ontology"):
        resolve_owl_path(config_path=config)


def test_project_config_names_an_existing_ontology(monkeypatch):
    from edam_core import CONFIG_PATH, resolve_owl_path

    monkeypatch.delenv("EDAM_OWL_PATH", raising=False)
    path = resolve_owl_path()
    assert path.startswith(str(CONFIG_PATH.parent))
    assert os.path.isfile(path)
