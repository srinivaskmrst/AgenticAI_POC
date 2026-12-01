# Multi-Agent AI: a simple Travel Planner

A small team of AI agents plans a business trip together.

> **Goal:** "Plan my 3-day Delhi business trip under ₹35,000."

## The 3 building blocks

| Building block | What it is | In this project |
|---|---|---|
| **Agent** | Has one job; uses the LLM to **decide** | Planner, Flight agent, Hotel agent, Budget agent |
| **Tool** | A plain function that gets **facts** or does maths | `search_flights`, `search_hotels`, `calculate_trip_cost` |
| **Shared memory** | One dictionary all agents read and write | `TripState` |

## The team

| Agent | Job |
|---|---|
| 🧭 **Planner** | Understands the goal. If something goes wrong, decides what to redo. |
| ✈️ **Flight agent** | Picks the flights |
| 🏨 **Hotel agent** | Picks the hotel |
| 💰 **Budget agent** | Adds up the cost and reports if it's over budget |

## How they work together

```
   START
     │
  Planner ◄──────────────┐
     │                   │  over budget? → Planner re-plans
  ┌──┴──────────┐        │
Flight agent  Hotel agent│  (they work at the same time)
  └──┬──────────┘        │
  Budget agent ──────────┘
     │ within budget
    END
```

## What you'll see

```
🧭 Planner: Bengaluru → Delhi, 3 days, budget ₹35,000
✈️  Flight agent: 6E 2131 + 6E 2178 = ₹11,500
🏨 Hotel agent: The Connaught Grand at ₹10,500/night
💰 Budget agent: total ₹38,500 ❌ over budget by ₹3,500
🧭 Planner (re-plan): ask the hotel agent to: find a cheaper hotel
🏨 Hotel agent: Karol Bagh Residency at ₹3,500/night
💰 Budget agent: total ₹24,500 ✅ within budget ₹35,000
```
The first plan is too expensive, so the team **notices and fixes it by itself**. That's what makes it *agentic*.
The agents' exact choices can vary between runs, because the LLM makes the decisions.

## The files (read in this order)

| File | What's inside |
|---|---|
| [`travel_planner/tools.py`](travel_planner/tools.py) | Sample flights and hotels + the tool functions |
| [`travel_planner/agents.py`](travel_planner/agents.py) | The shared memory and the 4 agents |
| [`travel_planner/graph.py`](travel_planner/graph.py) | The workflow: who runs next |
| [`travel_planner/llm.py`](travel_planner/llm.py) | One function, `ask_llm()`, that talks to the LLM (Groq) |
| [`main.py`](main.py) | Starts everything |

Every agent follows the same 4 steps:
```
1. READ   from shared memory
2. USE    a tool to get facts
3. THINK  with the LLM to decide
4. WRITE  the result to shared memory
```

## Run it

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env            # put your Groq key in .env
python main.py
python main.py "Plan my 2-day Delhi trip under ₹25,000"
```

## Try it yourself
1. Change the budget to ₹50,000. Does the Planner still need to re-plan?
2. Add a hotel to `HOTELS` in `tools.py` and see if the Hotel agent picks it.
3. Change the Hotel agent's instructions to "always pick the cheapest hotel". What changes?

## Next level (after this is clear)
- Calendar agent: fit flights around meeting times
- "The world changes": react to a flight cancellation
- Live APIs instead of sample data
- RAG memory: remember the traveller's preferences across trips
- A web UI that shows the agents working live
