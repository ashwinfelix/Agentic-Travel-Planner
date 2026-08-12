# server.py — FastAPI backend wiring the Stravl recommender + LangGraph itinerary
# planner to the terminal-themed web frontend in static/.

import threading
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

import recommender as rec
from agents import build_travel_graph, TravelState

_state = {"clf": None, "dest_feats": None, "graph": None}
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Training Stravl recommender model...")
    _state["clf"], _state["dest_feats"] = rec.train()
    print("Building itinerary agent graph...")
    _state["graph"] = build_travel_graph()
    print("Ready.")
    yield


app = FastAPI(title="Stravl Travel Planner", lifespan=lifespan)


class RecommendRequest(BaseModel):
    age_idxs: List[int]
    budget_idx: int
    season_idx: int
    exp_idxs: List[int]
    scenery_idxs: List[int]
    activity_idx: int
    safety_idx: int
    popularity_idx: int
    region_mode_idx: int
    region_codes: List[str] = []
    duration: int


class PlanRequest(BaseModel):
    city_country: str
    season_idx: int
    budget_idx: int
    duration: int
    n_travelers: int


@app.get("/api/options")
def get_options():
    return {
        "age_options": rec.AGE_OPTIONS,
        "budget_options": rec.BUDGET_OPTIONS,
        "season_options": rec.SEASON_OPTIONS,
        "experience_options": rec.EXPERIENCE_OPTIONS,
        "scenery_options": rec.SCENERY_OPTIONS,
        "activity_options": rec.ACTIVITY_OPTIONS,
        "safety_options": rec.SAFETY_OPTIONS,
        "popularity_options": rec.POPULARITY_OPTIONS,
        "regions": [{"code": c, "label": rec.REGION_LABELS[c]} for c in rec.REGION_CODES],
    }


@app.post("/api/recommend")
def recommend_endpoint(body: RecommendRequest):
    if _state["clf"] is None:
        raise HTTPException(503, "Model is still training, try again shortly")

    with _lock:
        user_row = rec.build_user_row(
            body.age_idxs, body.budget_idx, body.season_idx,
            body.exp_idxs, body.scenery_idxs,
            body.activity_idx, body.safety_idx, body.popularity_idx,
            body.region_mode_idx, set(body.region_codes),
        )
        ranked = rec.recommend(
            _state["clf"], user_row, _state["dest_feats"], top_n=5,
            region_codes=set(body.region_codes),
        )

    return {"ranked": ranked}


@app.post("/api/plan")
def plan_endpoint(body: PlanRequest):
    if _state["graph"] is None:
        raise HTTPException(503, "Itinerary engine is still starting up, try again shortly")

    destination, travel_dates, budget = rec.compute_trip_outputs(
        body.city_country, body.season_idx, body.budget_idx, body.duration, body.n_travelers
    )

    initial_state: TravelState = {
        "messages": [HumanMessage(content=f"Plan a trip to {destination}")],
        "destination": destination,
        "travel_dates": travel_dates,
        "budget": budget,
        "transport_plan": "",
        "hotel_plan": "",
        "attractions_plan": "",
        "budget_summary": "",
        "final_itinerary": "",
    }
    result = _state["graph"].invoke(initial_state)

    return {
        "destination": destination,
        "travel_dates": travel_dates,
        "budget": budget,
        "itinerary_markdown": result["final_itinerary"],
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")
