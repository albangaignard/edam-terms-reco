import json
import logging
from io import StringIO
import os
from typing import cast

import chainlit as cl
import pandas as pd
from langchain_core.runnables import Runnable
from langchain_core.runnables.config import RunnableConfig

from edam_core import (
    TERM_TYPES,
    EdamIndex,
    LLMOutputError,
    build_runnable,
    default_profile_label,
    parse_generated_terms,
    templateV1,
    templateV2,
)
from edam_strategies import (
    StrategyResult,
    compute_stats,
    strategy_v1,
    strategy_v2_or_v3,
    strategy_v4,
)
from llm_provider import build_provider_profiles

logging.basicConfig(level=logging.INFO)

# Built dynamically from config.yaml: {display_label: profile_key}
PROVIDER_PROFILES = build_provider_profiles()

index = EdamIndex.load()
print("Setup complete.")


@cl.set_chat_profiles
async def chat_profile():
    """Define different chat profiles for the assistant. Each profile can represent a different version of the EDAM term retrieval/generation process."""
    return [
        cl.ChatProfile(
            name="EDAM retriever V1",
            markdown_description="Embedding-search over EDAM ontology terms.",
            # icon="https://picsum.photos/200",
        ),
        cl.ChatProfile(
            name="EDAM generator and retriever V2",
            markdown_description="LLM generation of Bioinformatics tags + embedding-search over EDAM ontology terms.",
            # icon="https://picsum.photos/250",
        ),
        cl.ChatProfile(
            name="EDAM generator and retriever V3",
            markdown_description="LLM generation of Bioinformatics tags, including a subset of the prompt + embedding search over EDAM ontology terms.",
            # icon="https://picsum.photos/250",
        ),
        cl.ChatProfile(
            name="EDAM generator and retriever V4",
            markdown_description="LLM generation of Bioinformatics tags, including a subset of the prompt + per-term embedding search over EDAM to retrieve the Top-1 class",
            # icon="https://picsum.photos/250",
        ),
    ]


@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Cell counting microscopy",
            message="I want to count my cells on a microscopy image in the context of cardiology.",
        ),
        cl.Starter(
            label="Qiime2 (chatGPT) ",
            message="""
                Rapid advances in DNA-sequencing and bioinformatics technologies in the past two decades have substantially improved understanding of the microbial world. This growing understanding relates to the vast diversity of microorganisms; how microbiota and microbiomes affect disease1 and medical treatment; how microorganisms affect the health of the planet; and the nascent exploration of the medical, forensic, environmental and agricultural applications of microbiome biotechnology. Much of this work has been driven by marker-gene surveys (for example, bacterial/archaeal 16S rRNA genes, fungal internal-transcribed-spacer regions and eukaryotic 18S rRNA genes), which profile microbiota with varying degrees of taxonomic specificity and phylogenetic information. The field is now transitioning to integrate other data types, such as metabolite, metaproteome or metatranscriptome profiles.
            """,
        ),
        cl.Starter(
            label="KEGGGraph Bioconductor package",
            message="""
                KEGGGraph is an interface between KEGG pathway and graph object as well as a collection of tools to analyze, dissect and visualize these graphs. It parses the regularly updated KGML (KEGG XML) files into graph models maintaining all essential pathway attributes. The package offers functionalities including parsing, graph operation, visualization and etc.
                """,
        ),
        cl.Starter(
            label="Melissa Bioconductor package",
            message="""
                Melissa is a Baysian probabilistic model for jointly clustering and imputing single cell methylomes. This is done by taking into account local correlations via a Generalised Linear Model approach and global similarities using a mixture modelling approach.
                """,
        ),
        cl.Starter(
            label="ChEMBL webinar",
            message="""
                ChEMBL is a database of bioactivity for drugs and drug like compounds. This webinar provides an overview of the chemical biology resources at EMBL-EBI focusing on the ChEMBL database. In the first part, the webinar describes the structure of ChEMBL, how data is integrated and curated, and how you can access the information within ChEMBL. In the second part, some worked examples based on drug discovery scenarios have been illustrated. Each worked example will be accompanied by guidance and a demonstration showing how the ChEMBL interface can be used to extract relevant information for drug discovery initiatives.
            """,
        ),
    ]


@cl.on_chat_start
async def on_chat_start():
    chat_profile = cl.user_session.get("chat_profile")
    print(f"Chat profile: {chat_profile}")

    if chat_profile and "EDAM generator" in chat_profile:
        default_provider = default_profile_label(PROVIDER_PROFILES)  # active_profile of config.yaml
        settings = await cl.ChatSettings(
            [
                cl.input_widget.Select(
                    id="provider",
                    label="LLM Provider / Model",
                    values=list(PROVIDER_PROFILES.keys()),
                    initial_value=default_provider,
                )
            ]
        ).send()
        provider_label = settings.get("provider", default_provider)
        cl.user_session.set("runnable", build_runnable(PROVIDER_PROFILES[provider_label]))


@cl.on_settings_update
async def on_settings_update(settings):
    provider_label = settings.get("provider", default_profile_label(PROVIDER_PROFILES))
    cl.user_session.set("runnable", build_runnable(PROVIDER_PROFILES[provider_label]))


@cl.action_callback("download_edam_terms")
async def download_message(action):
    content = pd.read_json(StringIO(json.dumps(action.payload)))

    file_name = "edam_terms.csv"
    if "topics" in action.label.lower():
        file_name = "edam_topics.csv"
    elif "operations" in action.label.lower():
        file_name = "edam_operations.csv"
    elif "data" in action.label.lower():
        file_name = "edam_data.csv"
    elif "formats" in action.label.lower():
        file_name = "edam_formats.csv"

    content.to_csv(file_name, index=False)

    # ensure the path is correct for the file element
    file_path = os.path.abspath(file_name)
    if not os.path.exists(file_path):
        await cl.Message(content="Sorry, the file could not be found.").send()
        return
    print(f"File path for download: {file_path}")

    await cl.Message(
        content="Here are your EDAM terms:",
        elements=[cl.File(name=file_name, path=file_path, display="inline")],
    ).send()


async def send_table(title: str, csv_label: str, df: pd.DataFrame):
    await cl.Message(
        content=title,
        elements=[cl.Dataframe(data=df, display="inline", name="Dataframe")],
        actions=[
            cl.Action(
                name="download_edam_terms",
                label=csv_label,
                icon="file",
                payload=json.loads(df.to_json()),
            )
        ],
    ).send()


async def send_result(result: StrategyResult, retriever_only: bool = False):
    """Display one table (with CSV download) per non-empty category, then statistics."""
    if retriever_only:
        await send_table("Here are the relevant EDAM classes: ", "EDAM terms in CSV", result.merged)
    else:
        for title, csv_label, df in (
            ("Here are the relevant EDAM Topics: ", "EDAM topics in CSV", result.topics),
            ("Here are the relevant EDAM Operations: ", "EDAM operations in CSV", result.operations),
            ("Here are the relevant EDAM Data: ", "EDAM data in CSV", result.data),
            ("Here are the relevant EDAM Formats: ", "EDAM formats in CSV", result.formats),
        ):
            if not df.empty:
                await send_table(title, csv_label, df)

    stats = compute_stats(result.merged)
    if stats is None:
        await cl.Message(content="No relevant EDAM class found.").send()
        return
    await cl.Message(
        content=f"Here are the merged annotations statistics:\n"
        f"- Mean Similarity: {stats['mean_similarity']}\n"
        f"- Mean Child Terms: {stats['mean_child_terms']}"
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Main function to handle when user send a message to the assistant."""
    chat_profile = cl.user_session.get("chat_profile") or ""

    if chat_profile == "EDAM retriever V1":
        result = await strategy_v1(message.content, index.retrieve_from_all_classes)
        await send_result(result, retriever_only=True)

    elif "EDAM generator" in chat_profile:
        runnable = cast(Runnable, cl.user_session.get("runnable"))

        ## V2 uses templateV1, V3 and V4 use templateV2
        q = templateV2.format(input=message.content)
        if chat_profile == "EDAM generator and retriever V2":
            q = templateV1.format(input=message.content)

        msg = cl.Message(content="")
        async for chunk in runnable.astream(
            {"question": q},
            config=RunnableConfig(callbacks=[cl.LangchainCallbackHandler()]),
        ):
            await msg.stream_token(chunk)
        await msg.send()

        # now that we have LLM-generated JSON, we can parse it and retrieve relevant EDAM terms
        try:
            generated_terms = parse_generated_terms(msg.content)
        except LLMOutputError as exc:
            await cl.Message(content=f"Could not read the generated terms: {exc}").send()
            return

        if "V4" in chat_profile:
            result = await strategy_v4(generated_terms, index.retrieve_classes, TERM_TYPES)
        else:
            result = await strategy_v2_or_v3(generated_terms, index.retrieve_classes, TERM_TYPES)
        await send_result(result)

    else:
        print("Unknown chat profile, please select a valid chat profile.")
        await cl.Message(
            content="Unknown chat profile, please select a valid chat profile."
        ).send()
