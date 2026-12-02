import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edam_core import LLMHandle  # noqa: E402


def one_row(label: str = "Sequence alignment", class_id: str = "http://edamontology.org/operation_0292"):
    return pd.DataFrame(
        {
            "Preferred Label": [label],
            "Similarity": [0.8],
            "child_terms": [3.0],
            "Class ID": [class_id],
        }
    )


class FakeIndex:
    """Stands in for edam_core.EdamIndex: same async retrieve_* signatures, records calls."""

    def __init__(self):
        self.all_calls = []
        self.class_calls = []

    async def retrieve_from_all_classes(self, question):
        self.all_calls.append(question)
        return one_row()

    async def retrieve_classes(self, question, term_type, k=5):
        self.class_calls.append((question, term_type, k))
        return one_row(label=f"{term_type.value} match", class_id=f"http://edamontology.org/{term_type.value}_{len(self.class_calls)}")


def fenced(payload: dict) -> str:
    return "```json\n" + json.dumps(payload) + "\n```"


GENERATED = {
    "topic": {"Genomics": {"definition": "d", "prompt_subset": "s"}},
    "operation": {"Alignment": {"definition": "d", "prompt_subset": "s"}},
    "data": {},
    "format": {"FASTA": {"definition": "d", "prompt_subset": "s"}},
}

EMPTY_GENERATED = {"topic": {}, "operation": {}, "data": {}, "format": {}}


def fake_llm(answer: str | None = None, prompts: list | None = None, func=None) -> LLMHandle:
    """LLMHandle whose runnable returns `answer` (default: GENERATED) and records prompts."""
    text = answer if answer is not None else fenced(GENERATED)

    def respond(inputs):
        if prompts is not None:
            prompts.append(inputs["question"])
        return text

    return LLMHandle(profile="p", provider="fake", model="m", runnable=RunnableLambda(func or respond))


@pytest.fixture
def index():
    return FakeIndex()
