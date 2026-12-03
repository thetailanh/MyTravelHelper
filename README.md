# MyTravelHelper

A free, local-first travel assistant web application built with **Hugging Face `transformers`** (CPU) and **Streamlit**.

## Features
- **Overall & Aspect-Based Sentiment Analysis** for travel reviews (`price`, `service`, `rooms`, `food`, `location`, `cleanliness`).
- **Multi-Label Topic Detection** for travel reviews.
- **Intent Classification & Entity Extraction (NER + Travel Patterns)** for user travel requests.
- **Hugging Face Hub Explorer** to inspect and discover free models.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

> **Note:** On first run, `transformers` downloads the model weights into `~/.cache/huggingface/hub`. Do not submit or commit the cache folder.

## Deploying to Streamlit Community Cloud (Free)
1. Push `app.py`, `nlp_engine.py`, `model_registry.py`, `requirements.txt`, and `.streamlit/config.toml` to a public GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub (free tier).
3. Click **New app**, select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy!** — Streamlit Community Cloud will install `requirements.txt` (including CPU `torch`) and download the Hugging Face models automatically on startup.
