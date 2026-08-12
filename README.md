To run it:
uv init
uv sync
start virtual environment source .venv/bin/activate

uv run uvicorn server:app --reload
Then open http://127.0.0.1:8000 in a browser. (Startup takes ~15-20s while the recommender model trains — you'll see progress in the terminal running the server.)

The original CLI paths (uv run python main.py and uv run python recommender.py) still work unchanged if you ever want the plain terminal version.

One thing worth knowing: each /api/plan call took ~80s in my test since it's 5 sequential LLM calls (transport, hotel, attractions, budget, itinerary) — the spinner covers that, but it's not instant.