# main.py — Entry point for the Travel Planning Assistant

from langchain_core.messages import HumanMessage
from agents import build_travel_graph, TravelState
from recommender import get_trip_plan


def plan_trip(destination: str, travel_dates: str, budget: float) -> str:
    app = build_travel_graph()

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

    result = app.invoke(initial_state)
    return result["final_itinerary"]


if __name__ == "__main__":
    print("🌍 Stravl Trip Recommender + AI Itinerary Planner\n" + "=" * 40)

    # Step 1: interactively recommend a destination, dates, and budget
    destination, travel_dates, budget = get_trip_plan()

    # Step 2: hand those off to the multi-agent itinerary planner
    print("\n🧭 Generating your AI itinerary...\n" + "=" * 40)
    itinerary = plan_trip(
        destination=destination,
        travel_dates=travel_dates,
        budget=budget,
    )
    print(itinerary)