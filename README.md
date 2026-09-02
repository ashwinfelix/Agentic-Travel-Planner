# Agentic Travel Planner

A multi-agent AI travel planning system built with LangGraph, RAG, and FastAPI.

Five specialized LLM agents run in sequence — transport → hotel → attractions → budget → itinerary — each grounded by a FAISS vector store covering 8 world regions. An ML recommender scores destinations against your travel profile before the pipeline runs.

## Stack
`LangGraph` · `LangChain` · `FAISS` · `FastAPI` · `OpenAI` · `scikit-learn` · `uv`

## Architecture
```
User Input → ML Recommender → LangGraph Pipeline → Itinerary + Budget
                               (transport → hotel → attractions → budget → itinerary)
```
Each agent retrieves the top 6 relevant chunks from the knowledge base before generating its response.

## What's next
- [ ] Parallel agent execution to cut latency (~90s → ~30s)
- [ ] SSE streaming so output renders as it generates
- [ ] Persistent FAISS index (avoid rebuilding on every startup)
- [ ] Docker + cloud deployment

---

Built by [Ashwin M Felix](https://www.linkedin.com/in/ashwin-m-felix-86b707230/) · ashwinfelixmanoj@gmail.com
To run it:
first do git clone https://github.com/ashwinfelix/Agentic-Travel-Planner
uv init
uv sync
start virtual environment source .venv/bin/activate

uv run uvicorn server:app --reload
Then open http://127.0.0.1:8000 in a browser. (Startup takes ~15-20s while the recommender model trains — you'll see progress in the terminal running the server.)

The original CLI paths (uv run python main.py and uv run python recommender.py) still work unchanged if you ever want the plain terminal version.

One thing worth knowing: each /api/plan call took ~80s in my test since it's 5 sequential LLM calls (transport, hotel, attractions, budget, itinerary) — the spinner covers that, but it's not instant.

