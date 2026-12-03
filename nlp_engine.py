"""Core local NLP pipelines for MyTravelHelper using Hugging Face transformers."""

from functools import lru_cache
import re
from typing import Any, Dict, List, Tuple

from transformers import pipeline

from model_registry import MODEL_REGISTRY

ASPECT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "price": (
        "price",
        "cost",
        "expensive",
        "cheap",
        "affordable",
        "overpriced",
        "value",
        "budget",
        "fee",
        "rate",
        "worth",
        "money",
    ),
    "service": (
        "service",
        "staff",
        "reception",
        "waiter",
        "host",
        "manager",
        "helpful",
        "rude",
        "friendly",
        "check-in",
        "checkout",
        "concierge",
    ),
    "rooms": (
        "room",
        "rooms",
        "bed",
        "beds",
        "suite",
        "bathroom",
        "shower",
        "balcony",
        "mattress",
        "pillow",
        "spacious",
        "cramped",
        "ac",
    ),
    "food": (
        "food",
        "breakfast",
        "dinner",
        "lunch",
        "restaurant",
        "meal",
        "buffet",
        "coffee",
        "dish",
        "delicious",
        "tasty",
        "cuisine",
    ),
    "location": (
        "location",
        "central",
        "beach",
        "airport",
        "station",
        "metro",
        "walking",
        "distance",
        "neighborhood",
        "nearby",
        "view",
        "downtown",
    ),
    "cleanliness": (
        "clean",
        "cleanliness",
        "dirty",
        "spotless",
        "hygiene",
        "stain",
        "dust",
        "tidy",
        "housekeeping",
        "smell",
        "mold",
    ),
}

REVIEW_TOPICS: List[str] = [
    "Accommodation and Rooms",
    "Food and Dining",
    "Customer Service and Staff",
    "Pricing and Value for Money",
    "Location and Transportation",
    "Cleanliness and Hygiene",
    "Amenities and Wi-Fi",
    "Activities and Sightseeing",
]

USER_INTENTS: List[str] = [
    "Hotel or Accommodation Booking",
    "Flight or Transport Search",
    "Restaurant or Food Recommendation",
    "Itinerary and Trip Planning",
    "Attraction and Sightseeing Information",
    "Budget and Pricing Inquiry",
    "Complaint or Customer Feedback",
    "General Travel Question",
]

CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?;])\s+|,\s*(?:but|though|although|however|while|yet|and)\s+|\s+(?:but|however|although)\s+",
    flags=re.IGNORECASE,
)

MONEY_RE = re.compile(
    r"(?:under|around|about|max|budget of)?\s*(?:\$|€|£)\s?\d+(?:[.,]\d+)?(?:\s?(?:per night|a night|total))?|\b\d+(?:[.,]\d+)?\s?(?:USD|EUR|GBP|dollars|euros)\b",
    flags=re.IGNORECASE,
)
DURATION_RE = re.compile(
    r"\b\d+\s+(?:night|nights|day|days|week|weeks|hour|hours)\b",
    flags=re.IGNORECASE,
)
DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?|(?:next|this)\s+(?:week|weekend|month|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))\b",
    flags=re.IGNORECASE,
)
TRAVELERS_RE = re.compile(
    r"\b(?:\d+\s+(?:adult|adults|person|people|guest|guests|kid|kids|child|children)|family of \d+|solo traveler|couple)\b",
    flags=re.IGNORECASE,
)


@lru_cache(maxsize=1)
def get_sentiment_pipeline():
    """Load and cache the CPU sentiment-analysis pipeline."""
    return pipeline(
        "sentiment-analysis",
        model=MODEL_REGISTRY["sentiment"].model_id,
        device=-1,
    )


@lru_cache(maxsize=1)
def get_zeroshot_pipeline():
    """Load and cache the CPU zero-shot-classification pipeline."""
    return pipeline(
        "zero-shot-classification",
        model=MODEL_REGISTRY["zero_shot"].model_id,
        device=-1,
    )


@lru_cache(maxsize=1)
def get_ner_pipeline():
    """Load and cache the CPU token-classification (NER) pipeline."""
    return pipeline(
        "ner",
        model=MODEL_REGISTRY["ner"].model_id,
        aggregation_strategy="simple",
        device=-1,
    )


def split_into_clauses(text: str) -> List[str]:
    """Split review text into short clauses for aspect-based sentiment analysis."""
    raw_clauses = CLAUSE_SPLIT_RE.split(text.strip())
    return [c.strip(" ,.;:!?") for c in raw_clauses if len(c.strip(" ,.;:!?")) >= 4]


def _match_clause_aspects(clause: str, zeroshot_pipe: Any) -> List[str]:
    """Identify which travel aspects a clause discusses using keywords + zero-shot fallback."""
    lower = clause.lower()
    matched = [
        aspect
        for aspect, keywords in ASPECT_KEYWORDS.items()
        if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in keywords)
    ]
    if matched:
        return matched

    zs = zeroshot_pipe(
        clause,
        candidate_labels=list(ASPECT_KEYWORDS.keys()),
        multi_label=True,
    )
    return [
        label
        for label, score in zip(zs["labels"], zs["scores"])
        if score >= 0.55
    ]


def analyze_review_sentiment(text: str) -> Dict[str, Any]:
    """Run overall sentiment and aspect-based sentiment analysis on a travel review."""
    cleaned = text.strip()
    if not cleaned:
        return {"overall": None, "aspects": []}

    sent_pipe = get_sentiment_pipeline()
    zs_pipe = get_zeroshot_pipeline()

    overall_res = sent_pipe(cleaned[:1500], truncation=True)[0]
    clauses = split_into_clauses(cleaned)

    aspect_buckets: Dict[str, List[Tuple[str, str, float]]] = {}
    for clause in clauses:
        aspects = _match_clause_aspects(clause, zs_pipe)
        if not aspects:
            continue
        clause_sent = sent_pipe(clause, truncation=True)[0]
        for aspect in aspects:
            aspect_buckets.setdefault(aspect, []).append(
                (clause, clause_sent["label"], float(clause_sent["score"]))
            )

    aspect_results: List[Dict[str, Any]] = []
    for aspect, entries in aspect_buckets.items():
        pos_scores = [s for _, lbl, s in entries if lbl == "POSITIVE"]
        neg_scores = [s for _, lbl, s in entries if lbl == "NEGATIVE"]
        if len(pos_scores) > len(neg_scores):
            final_label = "POSITIVE"
            avg_conf = sum(pos_scores) / len(pos_scores)
        elif len(neg_scores) > len(pos_scores):
            final_label = "NEGATIVE"
            avg_conf = sum(neg_scores) / len(neg_scores)
        else:
            pos_sum = sum(pos_scores)
            neg_sum = sum(neg_scores)
            final_label = "POSITIVE" if pos_sum >= neg_sum else "NEGATIVE"
            avg_conf = max(pos_sum, neg_sum) / max(1, len(entries) // 2)

        aspect_results.append(
            {
                "aspect": aspect.title(),
                "sentiment": final_label,
                "confidence": round(avg_conf, 4),
                "evidence": "; ".join(c for c, _, _ in entries),
            }
        )

    return {
        "overall": {
            "label": overall_res["label"],
            "confidence": round(float(overall_res["score"]), 4),
        },
        "aspects": aspect_results,
    }


def detect_review_topics(text: str, threshold: float = 0.35) -> List[Dict[str, Any]]:
    """Detect travel-related topics mentioned in a review via multi-label zero-shot."""
    cleaned = text.strip()
    if not cleaned:
        return []

    zs_pipe = get_zeroshot_pipeline()
    result = zs_pipe(cleaned[:1500], candidate_labels=REVIEW_TOPICS, multi_label=True)

    topics: List[Dict[str, Any]] = []
    for label, score in zip(result["labels"], result["scores"]):
        topics.append(
            {
                "topic": label,
                "score": round(float(score), 4),
                "detected": float(score) >= threshold,
            }
        )
    return topics


def analyze_user_request(text: str) -> Dict[str, Any]:
    """Classify travel request intent and extract named + travel-specific entities."""
    cleaned = text.strip()
    if not cleaned:
        return {"top_intent": None, "intents": [], "entities": []}

    zs_pipe = get_zeroshot_pipeline()
    ner_pipe = get_ner_pipeline()

    intent_res = zs_pipe(cleaned[:1500], candidate_labels=USER_INTENTS, multi_label=False)
    intents = [
        {"intent": label, "score": round(float(score), 4)}
        for label, score in zip(intent_res["labels"], intent_res["scores"])
    ]

    entities: List[Dict[str, Any]] = []
    seen = set()

    for ent in ner_pipe(cleaned):
        word = ent["word"].strip()
        group = ent["entity_group"]
        key = (word.lower(), group)
        if word and key not in seen:
            seen.add(key)
            entities.append(
                {
                    "text": word,
                    "type": group,
                    "confidence": round(float(ent["score"]), 4),
                    "source": "Transformer NER",
                }
            )

    regex_patterns = [
        ("BUDGET", MONEY_RE),
        ("DURATION", DURATION_RE),
        ("DATE", DATE_RE),
        ("TRAVELERS", TRAVELERS_RE),
    ]
    for ent_type, pattern in regex_patterns:
        for match in pattern.finditer(cleaned):
            val = match.group(0).strip()
            key = (val.lower(), ent_type)
            if val and key not in seen:
                seen.add(key)
                entities.append(
                    {
                        "text": val,
                        "type": ent_type,
                        "confidence": 1.0,
                        "source": "Travel Pattern",
                    }
                )

    return {
        "top_intent": intents[0] if intents else None,
        "intents": intents,
        "entities": entities,
    }
