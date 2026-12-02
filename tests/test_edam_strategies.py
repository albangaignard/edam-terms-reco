import pandas as pd
import pytest

from conftest import EMPTY_GENERATED, fake_llm, fenced
from edam_core import EDAMTerms
from edam_strategies import STRATEGIES, compute_stats, run_strategy


@pytest.mark.asyncio
async def test_run_strategy_v1_uses_global_search(index):
    outcome = await run_strategy("v1", "align sequences", index, llm=None, timeout=1)
    assert len(outcome.result.merged) == 1
    assert outcome.result.topics.empty
    assert outcome.generated_terms is None
    assert outcome.llm is None
    assert index.all_calls == ["align sequences"]
    assert index.class_calls == []


@pytest.mark.asyncio
async def test_run_strategy_v2_uses_templateV1(index):
    prompts = []
    await run_strategy("v2", "align sequences", index, fake_llm(prompts=prompts), timeout=1)
    assert "align sequences" in prompts[0]
    assert "prompt_subset" not in prompts[0]


@pytest.mark.asyncio
async def test_run_strategy_v3_uses_templateV2(index):
    prompts = []
    outcome = await run_strategy("v3", "align sequences", index, fake_llm(prompts=prompts), timeout=1)
    assert "prompt_subset" in prompts[0]
    # V2/V3: one search per non-empty field, default k
    assert [(t, k) for _, t, k in index.class_calls] == [
        (EDAMTerms.TOPIC, 5),
        (EDAMTerms.OPERATION, 5),
        (EDAMTerms.FORMAT, 5),
    ]
    assert outcome.generated_terms["topic"]
    assert outcome.llm.profile == "p"
    assert len(outcome.result.merged) == 3


@pytest.mark.asyncio
async def test_run_strategy_v4_maps_each_term_top1(index):
    generated = {
        "topic": {"A": {"definition": "a"}, "B": {"definition": "b"}},
        "operation": {},
        "data": {},
        "format": {},
    }
    outcome = await run_strategy("v4", "text", index, fake_llm(answer=fenced(generated)), timeout=1)
    assert [(t, k) for _, t, k in index.class_calls] == [(EDAMTerms.TOPIC, 1), (EDAMTerms.TOPIC, 1)]
    assert set(outcome.result.topics["Generated term"]) == {"A", "B"}


@pytest.mark.asyncio
async def test_run_strategy_v4_all_empty(index):
    outcome = await run_strategy("v4", "text", index, fake_llm(answer=fenced(EMPTY_GENERATED)), timeout=1)
    assert outcome.result.merged.empty
    assert compute_stats(outcome.result.merged) is None


def test_compute_stats():
    merged = pd.DataFrame({"Similarity": [0.8, 0.6], "child_terms": [2.0, 3.0]})
    assert compute_stats(merged) == {"mean_similarity": 0.7, "mean_child_terms": 2.5}


@pytest.mark.asyncio
async def test_run_strategy_unknown(index):
    with pytest.raises(ValueError):
        await run_strategy("v9", "text", index, fake_llm(), timeout=1)


def test_strategies_list():
    assert STRATEGIES == ("v1", "v2", "v3", "v4")
