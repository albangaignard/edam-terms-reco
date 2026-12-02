import numpy as np
import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from edam_core import EDAMTerms, EdamIndex

EDAM = "http://edamontology.org/"


class FakeEncoder:
    def encode(self, text):
        return np.array([3.0, 4.0])


class FakeCollection:
    def __init__(self, name):
        self.name = name
        self.queries = []

    def query(self, query_embeddings, n_results):
        self.queries.append((query_embeddings, n_results))
        return {
            "distances": [[0.1]],
            "metadatas": [[{"class_id": EDAM + "operation_0292", "preferred_label": self.name}]],
        }


@pytest.fixture
def parts():
    graph = Graph()
    parent = URIRef(EDAM + "operation_0292")
    graph.add((URIRef(EDAM + "operation_1"), RDFS.subClassOf, parent))
    graph.add((URIRef(EDAM + "operation_2"), RDFS.subClassOf, URIRef(EDAM + "operation_1")))
    all_collection = FakeCollection("edam_all")
    per_type = {t.value: FakeCollection(f"edam_{t.value}") for t in EDAMTerms}
    return graph, all_collection, per_type


@pytest.mark.asyncio
async def test_retrieve_from_all_classes_queries_all_collection(parts):
    graph, all_collection, per_type = parts
    index = EdamIndex(FakeEncoder(), all_collection, per_type, graph)
    top = await index.retrieve_from_all_classes("align")
    assert all_collection.queries[0][1] == 10
    assert all(not c.queries for c in per_type.values())
    assert list(top.columns) == ["Preferred Label", "Similarity", "child_terms", "Class ID"]
    assert top.iloc[0]["Preferred Label"] == "edam_all"
    assert top.iloc[0]["Similarity"] == 0.9
    assert top.iloc[0]["child_terms"] == 2  # transitive subclasses
    # query vector is normalized to unit length
    assert all_collection.queries[0][0] == [[0.6, 0.8]]


@pytest.mark.asyncio
async def test_retrieve_classes_queries_type_collection(parts):
    graph, all_collection, per_type = parts
    index = EdamIndex(FakeEncoder(), all_collection, per_type, graph)
    top = await index.retrieve_classes("align", EDAMTerms.FORMAT, k=1)
    assert per_type["format"].queries[0][1] == 1
    assert not all_collection.queries
    assert top.iloc[0]["Preferred Label"] == "edam_format"
