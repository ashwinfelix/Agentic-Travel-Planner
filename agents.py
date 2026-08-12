# agents.py — Agent definitions, nodes, and LangGraph graph builder

import httpx
from typing import TypedDict, Annotated
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from config import API_KEY, BASE_URL, MODEL
from rag import build_rag_retriever


# ── State ─────────────────────────────────────────────────────────────────────

class TravelState(TypedDict):
    messages: Annotated[list, add_messages]
    destination: str
    travel_dates: str
    budget: float
    transport_plan: str
    hotel_plan: str
    attractions_plan: str
    budget_summary: str
    final_itinerary: str


# ── Agent Factory ──────────────────────────────────────────────────────────────

FORMAT_RULES = (
    "\n\nFormatting rules: respond in clean Markdown only. Use '## ' for section "
    "headings, '- ' for bullet points, and '**bold**' only around specific numbers "
    "or names that matter (prices, hotel names, flight numbers). Never use bold "
    "around whole sentences or headings you already marked with '## '. Do not use "
    "asterisks for anything other than '**bold**' (no '*' bullets, no italics). "
    "Keep it concise — no filler sentences."
)


def make_agent(llm, retriever, system_prompt: str):
    """Returns an agent function that retrieves context then generates a response."""
    def agent_fn(query: str) -> str:
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt + FORMAT_RULES + "\n\nKnowledge Base Context:\n{context}"),
            ("human", "{query}"),
        ])
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"context": context, "query": query})
    return agent_fn


# ── Agent Nodes ────────────────────────────────────────────────────────────────

def transport_node(state: TravelState, agent_fn) -> TravelState:
    query = f"Plan transport for a trip to {state['destination']} on {state['travel_dates']} with budget ${state['budget']}"
    return {**state, "transport_plan": agent_fn(query)}


def hotel_node(state: TravelState, agent_fn) -> TravelState:
    query = f"Recommend hotels in {state['destination']} for {state['travel_dates']} within ${state['budget'] * 0.4:.0f} hotel budget"
    return {**state, "hotel_plan": agent_fn(query)}


def attraction_node(state: TravelState, agent_fn) -> TravelState:
    query = f"Suggest top attractions and activities in {state['destination']} for {state['travel_dates']}"
    return {**state, "attractions_plan": agent_fn(query)}


def budget_node(state: TravelState, agent_fn) -> TravelState:
    query = (
        f"Create a budget breakdown for {state['destination']} trip.\n"
        f"Total budget: ${state['budget']}\n"
        f"Transport plan: {state['transport_plan'][:200]}\n"
        f"Hotel plan: {state['hotel_plan'][:200]}"
    )
    return {**state, "budget_summary": agent_fn(query)}


def itinerary_node(state: TravelState, llm) -> TravelState:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a travel coordinator. Synthesize all agent outputs into a clear, "
                    "day-by-day travel itinerary." + FORMAT_RULES +
                    "\nStructure it as: a '## Day X' heading per day with bullet points under "
                    "it, followed by a final '## Budget Summary' section."),
        ("human", """Create a final itinerary for {destination} ({travel_dates}):

TRANSPORT: {transport_plan}

HOTELS: {hotel_plan}

ATTRACTIONS: {attractions_plan}

BUDGET: {budget_summary}

Produce a concise, organized itinerary."""),
    ])
    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({
        "destination": state["destination"],
        "travel_dates": state["travel_dates"],
        "transport_plan": state["transport_plan"],
        "hotel_plan": state["hotel_plan"],
        "attractions_plan": state["attractions_plan"],
        "budget_summary": state["budget_summary"],
    })
    return {**state, "final_itinerary": result}


# ── Graph Builder ──────────────────────────────────────────────────────────────

def build_travel_graph():
    llm = ChatOpenAI(
        base_url=BASE_URL,
        model=MODEL,
        api_key=API_KEY,
        temperature=0.7,
        http_client=httpx.Client(verify=False),
    )
    retriever = build_rag_retriever()

    agents = {
        "transport":  make_agent(llm, retriever, "You are a Transport Agent. Recommend flights, trains, or car options with estimated costs."),
        "hotel":      make_agent(llm, retriever, "You are a Hotel Agent. Suggest accommodations with pricing tiers and booking tips."),
        "attraction": make_agent(llm, retriever, "You are an Attraction Agent. Recommend must-see sights, local experiences, and hidden gems."),
        "budget":     make_agent(llm, retriever, "You are a Budget Planner Agent. Create a realistic budget breakdown with cost-saving tips."),
    }

    graph = StateGraph(TravelState)
    graph.add_node("transport_agent",  lambda s: transport_node(s, agents["transport"]))
    graph.add_node("hotel_agent",      lambda s: hotel_node(s, agents["hotel"]))
    graph.add_node("attraction_agent", lambda s: attraction_node(s, agents["attraction"]))
    graph.add_node("budget_agent",     lambda s: budget_node(s, agents["budget"]))
    graph.add_node("itinerary_agent",  lambda s: itinerary_node(s, llm))

    graph.set_entry_point("transport_agent")
    graph.add_edge("transport_agent",  "hotel_agent")
    graph.add_edge("hotel_agent",      "attraction_agent")
    graph.add_edge("attraction_agent", "budget_agent")
    graph.add_edge("budget_agent",     "itinerary_agent")
    graph.add_edge("itinerary_agent",  END)

    return graph.compile()