"""Streamlit web interface for MyTravelHelper."""

import pandas as pd
import streamlit as st

from model_registry import get_model_table, search_huggingface_models
from nlp_engine import (
    analyze_review_sentiment,
    analyze_user_request,
    detect_review_topics,
    get_ner_pipeline,
    get_sentiment_pipeline,
    get_zeroshot_pipeline,
)

st.set_page_config(
    page_title="MyTravelHelper — Local AI Travel Assistant",
    page_icon="✈️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading sentiment model...")
def load_sentiment():
    return get_sentiment_pipeline()


@st.cache_resource(show_spinner="Loading zero-shot classification model...")
def load_zeroshot():
    return get_zeroshot_pipeline()


@st.cache_resource(show_spinner="Loading NER model...")
def load_ner():
    return get_ner_pipeline()


SAMPLE_REVIEWS = {
    "Mixed Hotel Review": (
        "The rooms were spotless and the bed was super comfortable, and the "
        "breakfast buffet food was delicious. However, the room service was "
        "slow and the price felt a bit overpriced for the location."
    ),
    "Positive Resort Review": (
        "Amazing beachfront location just 5 minutes from the airport! "
        "The staff were warm and helpful, the suite was spacious and clean, "
        "and dinner at the rooftop restaurant was great value for money."
    ),
    "Negative Hostel Review": (
        "Terrible experience. The bathroom was dirty, the street outside was "
        "noisy all night, and the front desk receptionist was rude when we asked "
        "for a refund. Cheap price, but definitely not worth it."
    ),
}

SAMPLE_REQUESTS = {
    "Hotel + Budget + Dates": (
        "I need to book a boutique hotel in Kyoto for 2 adults from "
        "December 15 to December 20 under $180 per night."
    ),
    "Flight Search": (
        "Find me a direct flight with Singapore Airlines from Hanoi to Tokyo "
        "next Friday for 5 days."
    ),
    "Food & Itinerary": (
        "Can you recommend authentic street food restaurants in Bangkok and "
        "plan a 3 days itinerary around the Grand Palace?"
    ),
}


def render_sidebar() -> None:
    st.sidebar.title("✈️ MyTravelHelper")
    st.sidebar.caption("100% Free & Local Hugging Face NLP + Streamlit")
    st.sidebar.markdown(
        """
        **Capabilities:**
        - Overall & Aspect-Based Review Sentiment
        - Multi-Label Review Topic Detection
        - User Request Intent Classification
        - Named & Travel Entity Extraction
        """
    )
    st.sidebar.divider()
    st.sidebar.subheader("Local Models (CPU)")
    for row in get_model_table():
        with st.sidebar.expander(f"{row['Role'].title()}: {row['Model Name'].split('/')[-1]}"):
            st.write(f"**ID:** `{row['Model Name']}`")
            st.write(f"**Task:** {row['Task']}")
            st.write(f"**Languages:** {row['Languages']}")
            st.write(f"**Size:** {row['Size']}")
            st.write(f"**Why:** {row['Reason for Choice']}")


def render_review_tab() -> None:
    st.subheader("Travel Review Analyzer")
    st.write(
        "Analyze overall sentiment, **aspect-based sentiment** (price, service, "
        "rooms, food, location, cleanliness), and **mentioned topics**."
    )

    sample_choice = st.selectbox(
        "Load a sample travel review (optional):",
        ["Custom"] + list(SAMPLE_REVIEWS.keys()),
        key="review_sample_select",
    )
    default_text = (
        SAMPLE_REVIEWS[sample_choice]
        if sample_choice != "Custom"
        else SAMPLE_REVIEWS["Mixed Hotel Review"]
    )

    review_text = st.text_area(
        "Enter a travel review:",
        value=default_text,
        height=130,
        key="review_input",
    )

    topic_threshold = st.slider(
        "Topic detection confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05,
    )

    if st.button("Analyze Review", type="primary", key="btn_analyze_review"):
        if not review_text.strip():
            st.warning("Please enter a travel review to analyze.")
            return

        load_sentiment()
        load_zeroshot()

        with st.spinner("Running local sentiment, aspect, and topic models..."):
            sentiment_res = analyze_review_sentiment(review_text)
            topics_res = detect_review_topics(review_text, threshold=topic_threshold)

        overall = sentiment_res["overall"]
        col1, col2 = st.columns(2)
        with col1:
            emoji = "🟢" if overall["label"] == "POSITIVE" else "🔴"
            st.metric(
                label="Overall Sentiment",
                value=f"{emoji} {overall['label']}",
                delta=f"{overall['confidence']:.1%} confidence",
            )
        with col2:
            detected_topics = [t["topic"] for t in topics_res if t["detected"]]
            st.metric(
                label="Detected Topics",
                value=f"{len(detected_topics)} topics",
                delta=", ".join(detected_topics[:3]) if detected_topics else "None above threshold",
            )

        st.markdown("#### Aspect-Based Sentiment Analysis")
        aspects = sentiment_res["aspects"]
        if aspects:
            aspect_cols = st.columns(min(len(aspects), 3))
            for idx, asp in enumerate(aspects):
                with aspect_cols[idx % 3]:
                    badge = "🟢" if asp["sentiment"] == "POSITIVE" else "🔴"
                    st.info(
                        f"**{asp['aspect']}** — {badge} **{asp['sentiment']}** "
                        f"({asp['confidence']:.1%})\n\n"
                        f"*Evidence:* \"{asp['evidence']}\""
                    )
            st.dataframe(pd.DataFrame(aspects), use_container_width=True, hide_index=True)
        else:
            st.info("No specific travel aspects (price, service, rooms, food, etc.) detected.")

        st.markdown("#### Topic Detection Scores")
        topics_df = pd.DataFrame(topics_res)
        st.bar_chart(topics_df.set_index("topic")["score"])
        st.dataframe(topics_df, use_container_width=True, hide_index=True)


def render_request_tab() -> None:
    st.subheader("Travel Request Assistant (Intent & Entity Extraction)")
    st.write(
        "Classify the user's **travel intent** and extract **named entities** "
        "(locations, organizations, people) plus **travel details** (budgets, dates, durations, travelers)."
    )

    req_choice = st.selectbox(
        "Load a sample user request (optional):",
        ["Custom"] + list(SAMPLE_REQUESTS.keys()),
        key="request_sample_select",
    )
    default_req = (
        SAMPLE_REQUESTS[req_choice]
        if req_choice != "Custom"
        else SAMPLE_REQUESTS["Hotel + Budget + Dates"]
    )

    request_text = st.text_area(
        "Enter a travel request:",
        value=default_req,
        height=110,
        key="request_input",
    )

    if st.button("Analyze Request", type="primary", key="btn_analyze_request"):
        if not request_text.strip():
            st.warning("Please enter a travel request to analyze.")
            return

        load_zeroshot()
        load_ner()

        with st.spinner("Classifying intent and extracting entities..."):
            req_res = analyze_user_request(request_text)

        top_intent = req_res["top_intent"]
        entities = req_res["entities"]

        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                label="Primary Intent",
                value=top_intent["intent"],
                delta=f"{top_intent['score']:.1%} confidence",
            )
        with col2:
            st.metric(
                label="Extracted Entities",
                value=f"{len(entities)} found",
            )

        st.markdown("#### Extracted Entities")
        if entities:
            st.dataframe(pd.DataFrame(entities), use_container_width=True, hide_index=True)
        else:
            st.info("No named or travel-specific entities detected.")

        st.markdown("#### Intent Confidence Distribution")
        intents_df = pd.DataFrame(req_res["intents"])
        st.bar_chart(intents_df.set_index("intent")["score"])

        st.markdown("#### Assistant Action Summary")
        entity_summary = ", ".join(f"{e['type']}: {e['text']}" for e in entities) or "None"
        st.success(
            f"**Detected Goal:** {top_intent['intent']}\n\n"
            f"**Key Parameters:** {entity_summary}"
        )


def render_explorer_tab() -> None:
    st.subheader("Model Registry & Hugging Face Hub Explorer")
    st.write("Models configured in `MyTravelHelper`:")
    st.dataframe(pd.DataFrame(get_model_table()), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Search Free Models on Hugging Face Hub")
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        task_tag = st.selectbox(
            "Pipeline Task",
            ["sentiment-analysis", "zero-shot-classification", "token-classification"],
        )
    with col2:
        query = st.text_input("Search keyword", value="distilbert")
    with col3:
        limit = st.number_input("Max results", min_value=1, max_value=15, value=5)

    if st.button("Search Hugging Face Hub"):
        with st.spinner("Querying Hugging Face Hub API..."):
            results = search_huggingface_models(task_tag, search_query=query, limit=int(limit))
        if results:
            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
        else:
            st.info("No matching models found.")


def main() -> None:
    render_sidebar()
    st.title("🌍 MyTravelHelper")
    st.caption(
        "Local Travel Text Analysis & Assistant powered by Hugging Face `transformers` (CPU) and `Streamlit`."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "📝 Travel Review Analyzer",
            "🧭 Travel Request Assistant",
            "🤗 Model Explorer",
        ]
    )
    with tab1:
        render_review_tab()
    with tab2:
        render_request_tab()
    with tab3:
        render_explorer_tab()


if __name__ == "__main__":
    main()
