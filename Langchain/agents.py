"""LANGCHAIN AGENTS: each agent = an LLM + a job (system prompt) + its tools.

create_agent() (from LangChain) builds a complete agent in ONE line. Inside, the agent runs a loop:
    LLM thinks → asks to call a tool → the tool runs → LLM reads the result → ... → final answer
The LLM decides by itself WHICH tools to call, WITH WHICH inputs, and HOW MANY times.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from tools import calculate_trip_cost, search_flights, search_hotels

load_dotenv(Path(__file__).parent.parent / ".env")  # the project's .env (GROQ_APIKey, GROQ_MODEL)

# The LLM (a LangChain chat model). All agents share it.
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), api_key=os.getenv("GROQ_APIKey"),
               max_retries=5)  # waits and retries if Groq's free plan is busy

flight_agent = create_agent(
    model=llm,
    tools=[search_flights],
    system_prompt="You are the Flight agent. Find the outbound and the return flights with search_flights "
                  "and pick the cheapest of each. Answer with both flight numbers and the total flight price.",
    name="flight_agent",
)

hotel_agent = create_agent(
    model=llm,
    tools=[search_hotels,search_flights],
    system_prompt="You are the Hotel agent for a business traveller. Find hotels with search_hotels. "
                  "Pick the best-rated hotel close to the office that keeps the trip within budget "
                  "(the flight cost is given to you). Answer with the hotel name and price per night. "
                  "Do not calculate totals.",
    name="hotel_agent",
)

budget_agent = create_agent(
    model=llm,
    tools=[calculate_trip_cost],
    system_prompt="You are the Budget agent. Use calculate_trip_cost with the flight total, the hotel price per "
                  "night and the number of days. Never do maths yourself. Then write a short final trip plan: "
                  "flights, hotel, the cost breakdown exactly as the tool returned it, and whether it fits the budget.",
    name="budget_agent",
)
