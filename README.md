# Agentic AI: Travel Planner (multi-agent demo)

A small, readable example of a **multi-agent AI system**: a team of AI agents that takes **one big goal**,
**plans**, **delegates**, **remembers** and **adapts** when things go wrong.

> Goal: *"Plan my 3-day Delhi business trip under ₹40,000."*

Built with **LangGraph** (the workflow) and **Groq** (the LLM), in Python 3.12.

---

## The team

| Agent | Job | Tool it uses |
|---|---|---|
| 🧭 **Planner** (orchestrator) | Understands the goal, hands out work, **re-plans** when something changes | none (it decides) |
| 📅 **Calendar agent** | Reads the meetings and works out when the traveller must arrive and can leave | `get_meetings` |
| ✈️ **Flight agent** | Picks outbound and return flights that fit the meetings | `search_flights` |
| 🏨 **Hotel agent** | Picks a hotel near the meetings | `search_hotels` |
| 💰 **Budget agent** | Adds up the cost and flags if it's over budget | `budget_breakdown` |
| 🌍 **World watch** | Keeps watching after the plan is made (demo: an airline cancels a flight) | none |

All agents share one **shared memory** (the LangGraph state), so each agent can use what the others found.

## The flow

```
One big goal
    │
 Planner ◄─────────────────────────────────────┐
    │                                          │  re-plans by itself
 Calendar agent                                │  (redoes ONLY what's needed)
  ┌─┴──────────────┐   in parallel             │
Flight agent   Hotel agent                     │
  └─┬──────────────┘                           │
 Budget agent ───── over budget? ──────────────┤
    │ ok                                       │
 World watch ────── something changed? ────────┘
    │ no
 Goal achieved 🏁
```

## What happens in the demo

| Round | What happens |
|---|---|
| **1** | Planner reads the goal → Calendar: *arrive by 12:00* → Flight & Hotel (in parallel) pick **6E 2131** and **The Connaught Grand** → Budget: **₹38,500 ✓** |
| 🌍 | **The world changes:** flight 6E 2131 is cancelled |
| **2** | Planner re-plans **only the flight** → AI 503 is pricier → Budget: **₹40,400 ✗ over by ₹400** |
| **3** | Planner re-plans **only the hotel** → CP Business Inn → Budget: **₹31,800 ✓** → nothing else changes → **Goal achieved** |

The agents' wording and choices can vary slightly between runs. That's the LLM deciding.

## Every agent follows the same 4 steps

```python
def flight_agent(state):
    1. read shared memory   → brief, schedule (from Planner and Calendar agent)
    2. call a tool          → tools.search_flights(...)
    3. LLM decides          → ask_json(FLIGHT_PROMPT, options, FlightChoice)
    4. write shared memory  → return {"flight": ..., "notes": [...]}
```

## Project files (read them in this order)

| File | What it is |
|---|---|
| [`travel_planner/data/`](travel_planner/data/) | Static sample data (JSON): flights, hotels, meetings, traveller |
| [`travel_planner/static_source.py`](travel_planner/static_source.py) | Reads the JSON files (used when `DATA_SOURCE=static`) |
| [`travel_planner/live_source.py`](travel_planner/live_source.py) | Stubs for real APIs (used when `DATA_SOURCE=live`) |
| [`travel_planner/tools.py`](travel_planner/tools.py) | The tools agents call: picks the data source, then filters, sorts and calculates |
| [`travel_planner/llm.py`](travel_planner/llm.py) | Talks to Groq: `ask()` returns text, `ask_json()` returns validated JSON |
| [`travel_planner/agents.py`](travel_planner/agents.py) | **The agents**: shared memory (`TripState`), prompts and one function per agent |
| [`travel_planner/graph.py`](travel_planner/graph.py) | **The workflow**: which agent runs next, parallel steps, re-plan loops |
| [`travel_planner/events.py`](travel_planner/events.py) | Agents announce what they do; the screen shows it |
| [`main.py`](main.py) | Run in the terminal |
| [`app.py`](app.py) | Run in the browser (live diagram, tool results, shared memory) |
| [`Flow_Visual_Diagrams/`](Flow_Visual_Diagrams/) | Animated concept diagrams |

## Static data now, live APIs later

```
agents.py ──► tools.py ──► DATA_SOURCE=static ──► static_source.py ──► data/*.json
                       └─► DATA_SOURCE=live   ──► live_source.py   ──► your APIs
```

- **Today:** `DATA_SOURCE=static` (the default). Edit the JSON files in `travel_planner/data/` to change flights, hotels or meetings.
- **Going live:** fill in the 4 functions in `live_source.py` (`get_traveller`, `get_meetings`, `get_flights`, `get_hotels`),
  returning the same fields as the JSON files, then set `DATA_SOURCE=live` in `.env`. **No agent code changes.**
- Each live function documents the exact fields it must return and suggests example APIs
  (flights: Amadeus/Skyscanner, hotels: Amadeus/Booking.com, meetings: Google/Outlook calendar).
- Filtering (arrival/departure times, cancelled flights) and maths stay in `tools.py`, so they work for both sources.

## Setup (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then put your Groq key in .env
```

## Run

```powershell
streamlit run app.py                                  # web UI (http://localhost:8501)
python main.py                                        # terminal
python main.py "Plan my 2-day Delhi trip under ₹30,000"
python main.py --calm                                 # no flight cancellation
python main.py --graph                                # print the workflow as a Mermaid diagram
```

## Try it yourself (exercises for candidates)

1. Change the budget in the goal to ₹35,000. What does the team do differently?
2. Add a **Cab agent** that books an airport taxi (new tool + new node + two edges in `graph.py`).
3. Make World watch simulate a hotel overbooking instead of a flight cancellation.
