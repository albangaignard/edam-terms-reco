"""REST API exposing the four EDAM annotation strategies.

Run with: uvicorn api.app:app   (or ./start_api.sh)
The ontology is set in config.yaml (`ontology`), overridable with the EDAM_OWL_PATH env var.
The LLM used by V2-V4 is chosen server-side (EDAM_LLM_PROFILE or config.yaml active_profile).
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request

from api.schemas import AnnotateRequest, AnnotationResponse, HealthResponse, llm_info, outcome_to_response
from edam_core import (
    EdamIndex,
    LLMOutputError,
    LLMProviderError,
    LLMTimeoutError,
    llm_timeout_seconds,
    load_llm_handle,
)
from edam_strategies import run_strategy

logger = logging.getLogger(__name__)

DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

STRATEGY_DESCRIPTIONS = {
    "v1": "Embedding search over all EDAM classes.",
    "v2": "LLM generation of bioinformatics tags + embedding search per EDAM category.",
    "v3": "LLM generation of tags with the supporting text excerpt + embedding search per EDAM category.",
    "v4": "LLM generation of tags with the supporting text excerpt + top-1 EDAM class per generated tag.",
}


def create_app(index=None, llm=None, load_llm: bool = True, env_file: Path = DEFAULT_ENV_FILE) -> FastAPI:
    """Build the API. `index`/`llm` can be injected (tests); otherwise they are loaded at startup.

    The EDAM index is built from the ontology set in config.yaml (or EDAM_OWL_PATH).

    Variables from `env_file` (the project's .env, as Chainlit does) are loaded at startup
    without overriding variables already set in the environment.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv(env_file, override=False)
        app.state.timeout = llm_timeout_seconds()
        app.state.index = index if index is not None else EdamIndex.load()
        app.state.llm = llm
        app.state.llm_error = "no LLM profile loaded"
        if llm is None and load_llm:
            try:
                app.state.llm = load_llm_handle()
            except Exception as exc:  # the API stays usable for V1
                app.state.llm_error = str(exc)
                logger.warning("LLM not available, V2-V4 disabled: %s", exc)
        yield

    app = FastAPI(
        title="EDAM terms recommender API",
        description="Recommend EDAM ontology terms for a free-text description, with 4 strategies.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request):
        return HealthResponse(status="ok", llm=llm_info(request.app.state.llm))

    @app.post(
        "/strategies/{strategy}",
        response_model=AnnotationResponse,
        description="; ".join(f"{k}: {v}" for k, v in STRATEGY_DESCRIPTIONS.items()),
        responses={
            502: {"description": "LLM error or unreadable LLM answer"},
            503: {"description": "LLM not configured on the server"},
            504: {"description": "LLM call timed out"},
        },
    )
    async def annotate(strategy: Literal["v1", "v2", "v3", "v4"], body: AnnotateRequest, request: Request):
        state = request.app.state
        if strategy != "v1" and state.llm is None:
            raise HTTPException(status_code=503, detail=f"LLM not configured: {state.llm_error}")
        try:
            outcome = await run_strategy(
                strategy, body.text, state.index, state.llm, timeout=state.timeout
            )
        except LLMTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except (LLMOutputError, LLMProviderError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return outcome_to_response(outcome)

    return app


app = create_app()
