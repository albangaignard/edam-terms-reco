"""Interface-independent EDAM annotation code, shared by the Chainlit app and the REST API.

Nothing heavy is imported at module level: the embedding model, Chroma and rdflib are only
loaded when the EDAM index is explicitly loaded.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
DEFAULT_LLM_TIMEOUT_SECONDS = 60.0
GENERATED_FIELDS = ("topic", "operation", "data", "format")


# a python enum  for "topic", "operation", "data", "format"
class EDAMTerms(Enum):
    TOPIC = "topic"
    OPERATION = "operation"
    DATA = "data"
    FORMAT = "format"


TERM_TYPES = {term.value: term for term in EDAMTerms}

SYSTEM_INSTRUCTION ="You're a very knowledgeable computational biologist who provides accurate and eloquent answers to biological questions."

# Prompt templates asking the LLM to generate EDAM-like terms in JSON
# format with 4 fields: topic, operation, data, format.

templateV1 = """
QUERY: 
Can you annotate with computational biology terms the following text: 

CONTEXT:
"
{input}
"

INSTRUCTIONS:
    - generate ONLY a JSON structure with the following 4 fields:
        - "topic": the specific bioinformatics or computational biologic scientific area
        - "operation": the specific bioinformatics data processing 
        - "data": the specific type of data
        - "format": the specific data format
    - for each of these fields, provide key value pairs with the top 5 most relevant terms, the key is the term label, the value is a short scientific definition.
    - if you don't find any relevant term for a field, return an empty dictionary for that field
    - ensure the JSON is correctly formatted
    - wrap the JSON in fenced code block like this: ```json ... ```
"""

templateV2 = """
QUERY: 
Can you annotate with computational biology terms the following text: 

CONTEXT:
"
{input}
"

INSTRUCTIONS:
    - generate ONLY a JSON structure with the following 4 fields:
        - "topic": the specific bioinformatics or computational biologic scientific area
        - "operation": the specific bioinformatics data processing 
        - "data": the specific type of data
        - "format": the specific data format
    - for each of these fields, provide key value pairs with the top 5 most relevant terms, 
        the key is the term label, 
        the value is a key-value object 
            ["definition": "short scientific definition",
             "prompt_subset": "the most relevant sentence extracted from the provided CONTEXT used to generate the term"].
    - if you don't find any relevant term for a field, return an empty dictionary for that field
    - ensure the JSON is correctly formatted
    - wrap the JSON in fenced code block like this: ```json ... ```
"""


class LLMOutputError(Exception):
    """The LLM answer could not be parsed into the expected JSON structure."""


class LLMProviderError(Exception):
    """The LLM provider call failed (unreachable, bad credentials, ...)."""


class LLMTimeoutError(Exception):
    """The LLM call did not finish within the allowed time."""

    def __init__(self, timeout: float):
        super().__init__(f"LLM call timed out after {timeout:g}s")
        self.timeout = timeout


def extract_json(text: str) -> str:
    # Look for fenced JSON
    # ```json, ```JSON or a bare ``` fence
    match = re.search(r"```[ \t]*(?:json)?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Fallback: try parsing whole text
    return text.strip()


def parse_generated_terms(text: str) -> dict[str, dict]:
    """Parse the LLM answer into {"topic": {...}, "operation": {...}, "data": {...}, "format": {...}}."""
    try:
        payload = json.loads(extract_json(text))
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"LLM answer is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise LLMOutputError("LLM answer is not a JSON object")
    for field in GENERATED_FIELDS:
        if field not in payload:
            raise LLMOutputError(f"LLM answer is missing the '{field}' field")
        if not isinstance(payload[field], dict):
            raise LLMOutputError(f"LLM answer field '{field}' is not a JSON object")
    return {field: payload[field] for field in GENERATED_FIELDS}


async def generate_terms(runnable: Runnable, prompt: str, timeout: float) -> dict[str, dict]:
    """Run the LLM on `prompt` within `timeout` seconds and return the parsed terms."""
    try:
        answer = await asyncio.wait_for(runnable.ainvoke({"question": prompt}), timeout)
    except asyncio.TimeoutError as exc:
        raise LLMTimeoutError(timeout) from exc
    except Exception as exc:
        raise LLMProviderError(f"LLM provider error: {exc}") from exc
    return parse_generated_terms(answer)


def llm_timeout_seconds() -> float:
    """LLM_TIMEOUT_SECONDS env var; invalid or non-positive values fall back to the default."""
    raw = os.getenv("LLM_TIMEOUT_SECONDS")
    if not raw:
        return DEFAULT_LLM_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning(
            "Invalid LLM_TIMEOUT_SECONDS=%r, using %gs", raw, DEFAULT_LLM_TIMEOUT_SECONDS
        )
        return DEFAULT_LLM_TIMEOUT_SECONDS
    return value


def resolve_profile_name() -> str:
    """Server-side LLM profile: EDAM_LLM_PROFILE env var, else config.yaml active_profile."""
    override = os.getenv("EDAM_LLM_PROFILE", "").strip()
    if override:
        return override
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["active_profile"]


def default_profile_label(profiles: dict[str, str], active: str | None = None) -> str:
    """Label (of {label: profile_key}) to preselect: the active profile, else the first one.

    `active` defaults to the server-side profile (EDAM_LLM_PROFILE, else config.yaml active_profile).
    """
    active = active or resolve_profile_name()
    for label, key in profiles.items():
        if key == active:
            return label
    return next(iter(profiles))


def build_runnable(profile_key: str) -> Runnable:
    from llm_provider import load_llm, load_profile

    model = load_llm(config_path=CONFIG_PATH, profile_name=profile_key)
    profile = load_profile(config_path=CONFIG_PATH, profile_name=profile_key)

    if profile.get("provider") == "lmstudio":
        # Models without system-role support: fold instruction into the human turn.
        prompt = ChatPromptTemplate.from_messages(
            [("human", f"{SYSTEM_INSTRUCTION}\n\n{{question}}")]
        )
    else:
        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_INSTRUCTION), ("human", "{question}")]
        )
    return prompt | model | StrOutputParser()


@dataclass
class LLMHandle:
    profile: str
    provider: str
    model: str
    runnable: Any  # langchain Runnable taking {"question": str} and returning str


def load_llm_handle(profile: str | None = None) -> LLMHandle:
    from llm_provider import load_profile

    name = profile or resolve_profile_name()
    settings = load_profile(config_path=CONFIG_PATH, profile_name=name)
    return LLMHandle(
        profile=name,
        provider=settings["provider"],
        model=settings["model"],
        runnable=build_runnable(name),
    )


# ---------------------------------------------------------------------------
# EDAM index: embeddings (Chroma) + ontology graph (rdflib)
# ---------------------------------------------------------------------------

RESULT_COLUMNS = ["Preferred Label", "Similarity", "child_terms", "Class ID"]

def resolve_owl_path(owl_path: str | None = None, config_path: Path = CONFIG_PATH) -> str:
    """Ontology to index: explicit path, else the EDAM_OWL_PATH env var, else `ontology` in config.yaml.

    A relative path in config.yaml is relative to the folder of config.yaml (the project folder).
    """
    override = owl_path or os.getenv("EDAM_OWL_PATH")
    if override:
        return override
    with open(config_path, encoding="utf-8") as f:
        configured = (yaml.safe_load(f) or {}).get("ontology")
    if not configured:
        raise ValueError(f"No 'ontology' entry in {config_path}: set it to the EDAM OWL file to use")
    return str(Path(config_path).resolve().parent / configured)


def count_sub_classes(uri, kg):
    query = f"""
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT (count(?subClass) as ?count) 
    WHERE {{
        ?subClass rdfs:subClassOf+ <{uri}> .
    }}
    """
    res = kg.query(query)
    return [row["count"] for row in res]


def gen_full_desc(row):
    ## Generate a full description of the ontology class
    ## TODO take into account inherited definitions from parents
    full_desc = f"""{row["Preferred Label"]}, also known as {row["Synonyms"]} is an ontology class. It is defined as follows: {row["Definitions"]}. This class is identified with the following identifier: {row["Class ID"]}. """
    return full_desc


def normalize_embedding_vectors(vectors):
    """Normalize vectors to unit length."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def normalize_query_vector(vector):
    """Normalize a single query vector to unit length."""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def _metadatas(df: pd.DataFrame) -> list[dict]:
    return [
        {
            "class_id": row["Class ID"],
            "preferred_label": row["Preferred Label"],
            "synonyms": str(row["Synonyms"]),
            "definitions": str(row["Definitions"]),
        }
        for _, row in df.iterrows()
    ]


def file_sha256(path) -> str:
    """SHA-256 of a file's content, used to detect that the ontology changed."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_collection(client, name: str, df: pd.DataFrame, encoder, ontology_hash: str, normalize: bool = False):
    """Return Chroma collection `name` for the classes in `df`, (re)building it when needed.

    The collection is reused only if it was built from the same ontology file (SHA-256 stored
    in its metadata) and holds one vector per class; otherwise it is deleted and rebuilt.
    """
    try:
        existing = client.get_collection(name=name)
    except Exception:
        existing = None

    if existing is not None:
        if (existing.metadata or {}).get("ontology_sha256") == ontology_hash and existing.count() == len(df):
            logger.info("Collection %s loaded from disk (%d classes)", name, len(df))
            return existing
        logger.warning("Collection %s is outdated (ontology changed or incomplete build), re-indexing", name)
        client.delete_collection(name=name)
    else:
        logger.warning("Collection %s not found, indexing %d classes", name, len(df))

    vectors = encoder.encode(df["full_desc"].tolist())
    if normalize:
        vectors = normalize_embedding_vectors(vectors)
    collection = client.create_collection(
        name=name, metadata={"hnsw:space": "cosine", "ontology_sha256": ontology_hash}
    )
    if len(df):
        collection.add(
            ids=[str(i) for i in range(len(df))],
            embeddings=vectors.tolist(),
            documents=df["full_desc"].tolist(),
            metadatas=_metadatas(df),
        )
    return collection


class EdamIndex:
    """Semantic search over EDAM classes, plus sub-class counts from the ontology."""

    def __init__(self, encoder, all_collection, collections: dict, graph):
        self.encoder = encoder
        self.all_collection = all_collection  # Chroma collection "edam_all"
        self.collections = collections  # {"topic": collection "edam_topic", ...}
        self.graph = graph

    @classmethod
    def load(
        cls,
        owl_path: str | None = None,
        chroma_path: str = "./chroma_data",
    ) -> "EdamIndex":
        """Load the EDAM ontology and the Chroma collections (built on first use).

        `owl_path` defaults to the EDAM_OWL_PATH env var, else the `ontology` entry of config.yaml.
        """
        owl_path = resolve_owl_path(owl_path)
        import chromadb
        from rdflib import Graph
        from sentence_transformers import SentenceTransformer

        graph = Graph()
        graph.parse(owl_path, format="xml")

        EDAM_CLASSES_QUERY = """
PREFIX rdfs:     <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl:      <http://www.w3.org/2002/07/owl#>
PREFIX oboInOwl: <http://www.geneontology.org/formats/oboInOwl#>

SELECT ?class ?label
       (GROUP_CONCAT(?synonym; separator="|") AS ?synonyms)
       (GROUP_CONCAT(?definition; separator="|") AS ?definitions)
       (GROUP_CONCAT(STR(?parent); separator="|") AS ?parents)
WHERE {
    ?class a owl:Class ;
           rdfs:label ?label .
    FILTER STRSTARTS(STR(?class), "http://edamontology.org/")
    FILTER NOT EXISTS { ?class owl:deprecated ?deprecated }
    OPTIONAL { ?class oboInOwl:hasExactSynonym|oboInOwl:hasNarrowSynonym
                     |oboInOwl:hasBroadSynonym|oboInOwl:hasRelatedSynonym ?synonym . }
    OPTIONAL { ?class oboInOwl:hasDefinition|rdfs:comment ?definition . }
    OPTIONAL { ?class rdfs:subClassOf ?parent . FILTER isIRI(?parent) }
}
GROUP BY ?class ?label
ORDER BY ?class
"""
        logger.info(f"Loading EDAM ontology from {owl_path}")
        rows = graph.query(EDAM_CLASSES_QUERY)
        logger.info(f"Loaded {len(rows)} non-deprecated EDAM classes from the ontology")

        df = pd.DataFrame(
            [[str(v) if v is not None else "" for v in row] for row in rows],
            columns=["Class ID", "Preferred Label", "Synonyms", "Definitions", "Parents"],
        )
        # The OPTIONAL joins repeat values: keep each value once, in order of appearance.
        for col in ["Synonyms", "Definitions", "Parents"]:
            df[col] = df[col].map(lambda v: "|".join(dict.fromkeys(x for x in v.split("|") if x)))
        df["Definitions"] = df["Definitions"].str.split().str.join(" ")  # one line, as in the CSV

        df["full_desc"] = df.apply(gen_full_desc, axis=1)

        encoder = SentenceTransformer("all-MiniLM-L6-v2")
        client = chromadb.PersistentClient(path=chroma_path)

        # Collections built from another ontology file (or another version of it) are re-indexed.
        ontology_hash = file_sha256(owl_path)
        all_collection = ensure_collection(client, "edam_all", df, encoder, ontology_hash)

        collections = {}
        for term in EDAMTerms:
            text_df = df[df["Class ID"].str.contains(".org/" + term.value + "_")].reset_index(drop=True)
            collections[term.value] = ensure_collection(
                client, f"edam_{term.value}", text_df, encoder, ontology_hash, normalize=True
            )

        logger.info("EDAM index ready: %s", list(collections))
        return cls(encoder, all_collection, collections, graph)

    def _search(self, collection, question: str, k: int) -> pd.DataFrame:
        search_vector = normalize_query_vector(self.encoder.encode(question))
        results = collection.query(query_embeddings=[search_vector.tolist()], n_results=k)

        distances = results["distances"][0] if results["distances"] else []
        metadatas = results["metadatas"][0] if results["metadatas"] else []
        if not distances:
            return pd.DataFrame(columns=RESULT_COLUMNS)

        # For cosine distance, similarity = 1 - distance
        top_k = pd.DataFrame(
            {
                "Similarity": [round(1 - d, 2) for d in distances],
                "Class ID": [m["class_id"] for m in metadatas],
                "Preferred Label": [m["preferred_label"] for m in metadatas],
            }
        )
        for c in top_k["Class ID"]:
            n_sub_classes = count_sub_classes(c, self.graph)[0]
            top_k.loc[top_k["Class ID"] == c, "child_terms"] = int(n_sub_classes)
        return top_k[RESULT_COLUMNS]

    async def retrieve_from_all_classes(self, question: str) -> pd.DataFrame:
        """Top-10 EDAM classes of any type for `question`."""
        return self._search(self.all_collection, question, k=10)

    async def retrieve_classes(self, question: str, term_type: EDAMTerms, k: int = 5) -> pd.DataFrame:
        """Top-k EDAM classes of one type (topic, operation, data, format) for `question`."""
        return self._search(self.collections[term_type.value], question, k)
