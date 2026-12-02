"""Request/response models of the EDAM annotation API (same shape for every strategy)."""

from __future__ import annotations

import math

import pandas as pd
from pydantic import BaseModel, Field

from edam_strategies import AnnotationOutcome, compute_stats


class AnnotateRequest(BaseModel):
    text: str = Field(min_length=1, description="Free text describing a tool, workflow or dataset.")


class TermMatch(BaseModel):
    class_id: str
    label: str
    similarity: float
    child_terms: int | None = Field(description="Number of more specific EDAM classes.")
    generated_term: str | None = Field(description="LLM-generated term this class was matched from (V4 only).")


class LLMInfo(BaseModel):
    profile: str
    provider: str
    model: str


class Stats(BaseModel):
    mean_similarity: float
    mean_child_terms: float


class AnnotationResponse(BaseModel):
    strategy: str
    llm: LLMInfo | None
    generated_terms: dict | None
    topics: list[TermMatch]
    operations: list[TermMatch]
    data: list[TermMatch]
    formats: list[TermMatch]
    merged: list[TermMatch]
    stats: Stats | None


class HealthResponse(BaseModel):
    status: str
    llm: LLMInfo | None


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def dataframe_to_terms(df: pd.DataFrame) -> list[TermMatch]:
    terms = []
    for row in df.to_dict(orient="records"):
        child_terms = row.get("child_terms")
        generated = row.get("Generated term")
        terms.append(
            TermMatch(
                class_id=row["Class ID"],
                label=row["Preferred Label"],
                similarity=round(float(row["Similarity"]), 2),
                child_terms=None if _missing(child_terms) else int(child_terms),
                generated_term=None if _missing(generated) else str(generated),
            )
        )
    return terms


def llm_info(llm) -> LLMInfo | None:
    if llm is None:
        return None
    return LLMInfo(profile=llm.profile, provider=llm.provider, model=llm.model)


def outcome_to_response(outcome: AnnotationOutcome) -> AnnotationResponse:
    result = outcome.result
    stats = compute_stats(result.merged)
    return AnnotationResponse(
        strategy=outcome.strategy,
        llm=llm_info(outcome.llm),
        generated_terms=outcome.generated_terms,
        topics=dataframe_to_terms(result.topics),
        operations=dataframe_to_terms(result.operations),
        data=dataframe_to_terms(result.data),
        formats=dataframe_to_terms(result.formats),
        merged=dataframe_to_terms(result.merged),
        stats=Stats(**stats) if stats else None,
    )
