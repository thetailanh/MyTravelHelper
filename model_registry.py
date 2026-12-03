"""Model registry and Hugging Face Hub discovery utilities for MyTravelHelper."""

from dataclasses import dataclass
from typing import List, Dict, Any

from huggingface_hub import HfApi


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a local Hugging Face model used in MyTravelHelper."""

    key: str
    model_id: str
    task: str
    pipeline_task: str
    languages: str
    size_info: str
    reason: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "sentiment": ModelSpec(
        key="sentiment",
        model_id="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        task="Sentiment Analysis & Aspect Polarity",
        pipeline_task="sentiment-analysis",
        languages="English",
        size_info="~67M params (~268 MB)",
        reason=(
            "Fast DistilBERT model fine-tuned on SST-2; runs smoothly on CPU "
            "with low RAM footprint and high accuracy for review polarity."
        ),
    ),
    "zero_shot": ModelSpec(
        key="zero_shot",
        model_id="typeform/distilbert-base-uncased-mnli",
        task="Zero-Shot Classification (Intents, Topics & Aspect Routing)",
        pipeline_task="zero-shot-classification",
        languages="English",
        size_info="~67M params (~268 MB)",
        reason=(
            "Compact DistilBERT NLI model instead of heavy BART-large (~1.6 GB), "
            "enabling intent classification, topic detection, and aspect detection "
            "within Streamlit Community Cloud's free 1 GB RAM limit."
        ),
    ),
    "ner": ModelSpec(
        key="ner",
        model_id="dslim/distilbert-NER",
        task="Named Entity Recognition (NER)",
        pipeline_task="ner",
        languages="English",
        size_info="~66M params (~260 MB)",
        reason=(
            "Lightweight distilled BERT model trained on CoNLL-2003 for extracting "
            "LOC, ORG, PER, and MISC entities from user travel requests on CPU."
        ),
    ),
}


def get_model_table() -> List[Dict[str, str]]:
    """Return model specifications as a list of dictionaries for display."""
    return [
        {
            "Role": spec.key,
            "Model Name": spec.model_id,
            "Task": spec.task,
            "Languages": spec.languages,
            "Size": spec.size_info,
            "Reason for Choice": spec.reason,
        }
        for spec in MODEL_REGISTRY.values()
    ]


def search_huggingface_models(
    pipeline_tag: str,
    search_query: str = "",
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Query Hugging Face Hub for top free models matching a pipeline task."""
    api = HfApi()
    models = api.list_models(
        filter=pipeline_tag,
        search=search_query or None,
        sort="downloads",
        limit=limit,
    )
    results: List[Dict[str, Any]] = []
    for m in models:
        results.append(
            {
                "model_id": m.id,
                "downloads": getattr(m, "downloads", 0),
                "likes": getattr(m, "likes", 0),
                "pipeline_tag": getattr(m, "pipeline_tag", pipeline_tag),
                "private": getattr(m, "private", False),
            }
        )
    return results
