# Multi-Agent AI with LangGraph: a simple Travel Planner

Three AI agents plan a business trip, one after another.

> **Trip:** 3 days, Bengaluru → Delhi, budget ₹35,000

## The building blocks

| Building block | What it is | In this project |
|---|---|---|
| **Function (tool)** | Plain Python that gets facts or does maths | `search_flights`, `search_hotels`, `calculate_trip_cost` |
| **Agent** | A function that calls tools and uses the LLM to **decide** | Flight agent, Hotel agent, Budget agent |
| **Shared memory** | One dictionary that every agent reads and writes | `TripState` |
| **Graph** | LangGraph: agents are **nodes**, the order is **edges** | `build_graph()` |

## Every agent does the same 4 steps

```
1. READ    from the shared memory
2. CALL    a function to get facts          (our code calls it directly)
3. DECIDE  with the LLM
4. WRITE   the result to the shared memory   (by returning a dict)
```

## The workflow

```
START → flight_agent → hotel_agent → budget_agent ──within_budget──► itinerary_agent → END
                            ▲              │
                            └─over_budget──┘   (feedback: "pick a hotel under ₹8,750/night")
```
- **Normal edge** (`add_edge`): always goes to the same next agent.
- **Conditional edge** (`add_conditional_edges`): after the Budget agent, `check_budget()` returns a label
  (`"over_budget"` or `"within_budget"`), and a dictionary maps that label to the next agent.
- The Hotel agent can try at most 3 times, so the loop can't run forever.

## What you'll see

```
✈️  FLIGHT AGENT
   📞 search_flights('Bengaluru', 'Delhi') → ['6E 2131', 'AI 503']
   📞 search_flights('Delhi', 'Bengaluru') → ['6E 2178', 'AI 504']
   🧠 LLM decided: 6E 2131 + 6E 2178  (cheapest flights)

🏨 HOTEL AGENT
   🧠 LLM decided: The Connaught Grand at ₹10,500/night  (highest rating, nearest to office)

💰 BUDGET AGENT
   📞 calculate_trip_cost(11500, 10500, 3) → total ₹38,500
   ❌ over budget by ₹3,500 → sending the Hotel agent back

🏨 HOTEL AGENT
   📨 feedback from Budget agent: ... Pick a hotel that costs at most ₹8,750 per night.
   🧠 LLM decided: CP Business Inn at ₹6,200/night

💰 BUDGET AGENT
   📞 calculate_trip_cost(11500, 6200, 3) → total ₹29,900
   ✅ within budget (₹29,900 of ₹35,000)

🗺️  ITINERARY AGENT
   🧠 LLM wrote the itinerary
```
The LLM makes the decisions, so its wording and choices can vary between runs.

## How the shared memory grows

| After | Shared memory (`TripState`) |
|---|---|
| start | `from_city, to_city, days, budget` |
| Flight agent | + `flights` |
| Hotel agent | + `hotel`, `hotel_tries` (on a retry it reads `feedback`) |
| Budget agent | + `cost`, `within_budget`, `feedback` (it reads `flights` and `hotel`) |
| Itinerary agent | + `itinerary` (it reads everything) |

## The files (read in this order)

| File | What's inside |
|---|---|
| [`travel_planner/tools.py`](travel_planner/tools.py) | Sample data + 3 plain functions |
| [`travel_planner/llm.py`](travel_planner/llm.py) | `ask_llm()` (text) and `ask_llm_json()` (JSON) |
| [`travel_planner/agents.py`](travel_planner/agents.py) | Shared memory + the 3 agents |
| [`travel_planner/graph.py`](travel_planner/graph.py) | Nodes and edges |
| [`main.py`](main.py) | Sets the trip, runs the graph, prints the plan |

## Run it

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env            # put your Groq key in .env
python main.py
```

## Lessons from this project
- **Code does the maths, the LLM decides.** When the Hotel agent wasn't told the per-night limit,
  it guessed "within budget" and was wrong. Once code worked out the limit, it chose correctly.
- **Agents talk only through shared memory.** The Hotel agent never calls the Flight agent; it reads `flights`.

## Next level: tool calling
Today, **our code** calls `search_flights()`. With tool calling, **the LLM decides** which function to call
and with which inputs. To get there you'd add `@tool` to the functions, `llm.bind_tools([...])` in the agent,
and a `ToolNode` + `tools_condition` in the graph.
