"""LANGCHAIN AGENTS: each agent = an LLM + a job (system prompt) + its tools.

create_agent() (from LangChain) builds a complete agent in ONE call. Inside, the agent runs a loop:
    LLM thinks → asks to call a tool → the tool runs → LLM reads the result → ... → final answer
The LLM decides by itself WHICH tools to call, WITH WHICH inputs, and HOW MANY times.

The same agents can run on different LLMs: LangChain gives every chat model the same interface,
so switching Groq ↔ Gemini changes ONE line (make_llm) and nothing else.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from travel_planner.tools import calculate_trip_cost, search_flights, search_hotels

# Reads the API keys and model names from .env, and the LangSmith settings:
# with LANGSMITH_TRACING=true, LangChain/LangGraph automatically record every agent, LLM call and tool call
# in the LangSmith project LANGSMITH_PROJECT (see https://smith.langchain.com). No code needed.
load_dotenv()

MODELS = {  # the choices shown in the web page: label → provider
    "Groq": "groq",
    "Google Gemini": "gemini",
}


def make_llm(provider: str):
    """The LLM (a LangChain chat model). max_retries: wait and retry if the free plan is busy."""
    if provider == "gemini":
        # Gemini's free plan allows only 5 requests per minute, so space the calls out (1 every 15 seconds).
        # A paid plan can raise GEMINI_REQUESTS_PER_MINUTE in .env.
        per_minute = int(os.getenv("GEMINI_REQUESTS_PER_MINUTE", "4"))
        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
                                      google_api_key=os.getenv("GEMINI_API_KEY"), max_retries=5,
                                      rate_limiter=InMemoryRateLimiter(requests_per_second=per_minute / 60,
                                                                       check_every_n_seconds=0.5))
    return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), api_key=os.getenv("GROQ_APIKey"),
                    max_retries=5)


@lru_cache  # build the agents once per provider, then reuse them
def get_agents(provider: str = "groq") -> dict:
    llm = make_llm(provider)
    return {
        "flight_agent": create_agent(
            model=llm,
            tools=[search_flights],
            system_prompt="You are the Flight agent. Find the outbound and the return flights with search_flights "
                          "and pick the cheapest of each. Answer with both flight numbers, their prices and the "
                          "total flight price.",
            name="flight_agent",
        ),
        "hotel_agent": create_agent(
            model=llm,
            tools=[search_hotels],
            system_prompt="You are the Hotel agent for a business traveller. Find hotels with search_hotels and "
                          "pick the best-rated hotel closest to the office. If the Budget agent gives you a price "
                          "limit, you MUST pick a hotel within it. Answer with the hotel name and price per night. "
                          "Do not calculate totals.",
            name="hotel_agent",
        ),
        "budget_agent": create_agent(
            model=llm,
            tools=[calculate_trip_cost],
            system_prompt="You are the Budget agent. Use calculate_trip_cost with the total flight price, the hotel "
                          "price per night and the number of days. Never do maths yourself. Answer with the cost "
                          "breakdown exactly as the tool returned it and whether it fits the budget.",
            name="budget_agent",
        ),
        "itinerary_agent": create_agent(
            model=llm,
            tools=[],  # needs no tools: everything it needs is already in the shared memory
            system_prompt="You are the Itinerary agent. Write a short day-by-day trip plan with the flights and "
                          "hotel, then the cost breakdown exactly as given and whether it fits the budget. "
                          "Do not calculate anything.",
            name="itinerary_agent",
        ),
    }
