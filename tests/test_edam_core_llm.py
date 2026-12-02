import asyncio

import pytest
from langchain_core.runnables import RunnableLambda

from edam_core import (
    LLMOutputError,
    LLMProviderError,
    LLMTimeoutError,
    generate_terms,
    llm_timeout_seconds,
    parse_generated_terms,
    resolve_profile_name,
)

GOOD = '```json\n{"topic": {"Genomics": "d"}, "operation": {}, "data": {}, "format": {}}\n```'


def test_parse_handles_prose_around_fence():
    out = parse_generated_terms("Sure, here it is:\n" + GOOD + "\nHope it helps")
    assert out["topic"] == {"Genomics": "d"}
    assert out["format"] == {}


def test_parse_rejects_invalid_json():
    with pytest.raises(LLMOutputError):
        parse_generated_terms("not json")


@pytest.mark.parametrize(
    "payload",
    [
        '{"topic": {}, "operation": {}, "data": {}}',  # missing format
        '{"topic": [], "operation": {}, "data": {}, "format": {}}',  # list, not dict
        '["topic"]',  # not an object at all
    ],
)
def test_parse_rejects_missing_or_non_dict_fields(payload):
    with pytest.raises(LLMOutputError):
        parse_generated_terms(payload)


@pytest.mark.asyncio
async def test_generate_terms_ok():
    runnable = RunnableLambda(lambda _: GOOD)
    out = await generate_terms(runnable, "p", timeout=1)
    assert out["topic"] == {"Genomics": "d"}


@pytest.mark.asyncio
async def test_generate_terms_timeout():
    async def slow(_):
        await asyncio.sleep(2)
        return GOOD

    with pytest.raises(LLMTimeoutError) as exc:
        await generate_terms(RunnableLambda(slow), "p", timeout=0.1)
    assert exc.value.timeout == 0.1


@pytest.mark.asyncio
async def test_generate_terms_provider_error():
    def boom(_):
        raise RuntimeError("401 invalid api key")

    with pytest.raises(LLMProviderError):
        await generate_terms(RunnableLambda(boom), "p", timeout=1)


def test_timeout_env(monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    assert llm_timeout_seconds() == 60
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "5")
    assert llm_timeout_seconds() == 5


def test_profile_env_override(monkeypatch):
    monkeypatch.setenv("EDAM_LLM_PROFILE", "albert-default")
    assert resolve_profile_name() == "albert-default"
    monkeypatch.delenv("EDAM_LLM_PROFILE")
    import yaml
    from edam_core import CONFIG_PATH

    assert resolve_profile_name() == yaml.safe_load(CONFIG_PATH.read_text())["active_profile"]


@pytest.mark.parametrize("fence", ["```JSON", "```", "``` json"])
def test_parse_accepts_other_fence_styles(fence):
    text = fence + '\n{"topic": {"A": "d"}, "operation": {}, "data": {}, "format": {}}\n```'
    assert parse_generated_terms(text)["topic"] == {"A": "d"}


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_timeout_env_invalid_falls_back_to_default(monkeypatch, value):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", value)
    assert llm_timeout_seconds() == 60


PROFILES = {
    "Groq - gpt-oss-120b": "groq-default",
    "Albert - Mistral-Small": "albert-default",
    "LMStudio - qwen": "lmstudio-local",
}


def test_default_profile_label_is_the_active_profile():
    from edam_core import default_profile_label

    assert default_profile_label(PROFILES, active="lmstudio-local") == "LMStudio - qwen"


def test_default_profile_label_falls_back_to_first_profile():
    from edam_core import default_profile_label

    assert default_profile_label(PROFILES, active="unknown") == "Groq - gpt-oss-120b"


def test_default_profile_label_uses_server_side_profile(monkeypatch):
    from edam_core import default_profile_label

    monkeypatch.setenv("EDAM_LLM_PROFILE", "albert-default")
    assert default_profile_label(PROFILES) == "Albert - Mistral-Small"
