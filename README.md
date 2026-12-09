# Multi-Agent AI with LangChain + LangGraph: a simple Travel Planner

Four AI agents plan a business trip together, and a person approves it.

> **Trip:** 3 days, Bengaluru → Delhi, budget ₹35,000

## The building blocks

| Building block | What it is | In this project |
|---|---|---|
| **Tool** | A Python function marked with `@tool`; the LLM can ask to call it | `search_flights`, `search_hotels`, `calculate_trip_cost` |
| **Agent** | LangChain `create_agent()`: an LLM + a job (system prompt) + its tools | Flight, Hotel, Budget, Itinerary agents |
| **Shared memory** | One dictionary that every step reads and writes | `TripState` |
| **Graph** | LangGraph: the steps are **nodes**, the order is **edges** | `build_graph()` |

**LangChain builds the agents. LangGraph decides the order, carries the shared memory, and pauses for the human.**

## How an agent works (tool calling)

```
step gives the agent a task → LLM thinks → LLM asks to call a tool → tool runs → LLM reads the result → ... → final answer
```
The **LLM** decides which tool to call, with which inputs, and how many times.
Each graph step calls `ask_agent(agent, name, task)`, which prints the tool calls and returns the agent's answer.

## The workflow

```
START → flight_step → hotel_step → budget_step ──within_budget──► human_approval ──approved──► itinerary_step → END
                          ▲             │                               │
                          └─over_budget─┘                               └──rejected──► END
              (feedback: "pick a hotel under ₹8,750/night")
```
- **Normal edge** (`add_edge`): always goes to the same next step.
- **Conditional edge** (`add_conditional_edges`): a function (`check_budget`, `check_approval`) returns a label,
  and a dictionary maps that label to the next step.
- The Hotel agent can try at most 3 times (`MAX_HOTEL_TRIES`), so the loop can't run forever.
- **Code does the maths, the LLM decides.** The Budget agent calls `calculate_trip_cost`; `budget_step` reads the
  tool's exact result (not the LLM's wording) to choose the route and to work out the per-night limit.

## What you'll see

```
✈️  FLIGHT AGENT
   🔧 the LLM decided to call search_flights({'from_city': 'Bengaluru', 'to_city': 'Delhi'})
   🔧 the LLM decided to call search_flights({'from_city': 'Delhi', 'to_city': 'Bengaluru'})
   ✅ 6E 2131 (₹5,900) + 6E 2178 (₹5,600) = ₹11,500

🏨 HOTEL AGENT
   🔧 the LLM decided to call search_hotels({'city': 'Delhi'})
   ✅ The Connaught Grand – ₹10,500 per night

💰 BUDGET AGENT
   🔧 the LLM decided to call calculate_trip_cost({'days': 3, 'flight_total': 11500, 'hotel_price_per_night': 10500})
   ❌ over budget by ₹3,500 → sending the Hotel agent back

🏨 HOTEL AGENT
   ✅ CP Business Inn – ₹6,200 per night

💰 BUDGET AGENT
   ✅ within budget (₹29,900 of ₹35,000)

🙋 Do you approve this trip plan?   Approve? (y/n) [auto-reject in 10s]: y

🗺️  ITINERARY AGENT
   ✅ Day-by-day itinerary ...
```
The LLM makes the decisions, so its wording and choices can vary between runs.

## How the shared memory grows

| After | Shared memory (`TripState`) |
|---|---|
| start | `from_city, to_city, days, budget` |
| Flight step | + `flight_plan` |
| Hotel step | + `hotel_plan`, `hotel_tries` (on a retry it reads `feedback`) |
| Budget step | + `cost`, `within_budget`, `feedback` |
| Human approval | + `approved` |
| Itinerary step | + `itinerary` |

## Human in the loop

| LangGraph piece | Where | What it does |
|---|---|---|
| `interrupt({...})` | `human_approval` in `graph.py` | **pauses** the graph and sends the plan to the person |
| `InMemorySaver()` checkpointer | `graph.compile(checkpointer=...)` | **saves** the shared memory while paused |
| `thread_id` in the config | `main.py` / `app.py` | says **which** paused run to continue |
| `Command(resume=answer)` | `main.py` / `app.py` | sends the answer back; `interrupt()` returns it and the graph **continues** |

In the terminal you answer `y`/`n`; on the web page a **popup** shows **Approve** and **Reject**.
If nobody answers within `APPROVAL_TIMEOUT_SECONDS` (10 seconds, in `graph.py`), the trip is rejected
automatically: `interrupt()` never times out, so `main.py` / `app.py` enforce the deadline and resume with
`{"approved": False, "timed_out": True}`.

## The files (read in this order)

| File | What's inside |
|---|---|
| [`travel_planner/tools.py`](travel_planner/tools.py) | Sample data + 3 `@tool` functions |
| [`travel_planner/agents.py`](travel_planner/agents.py) | The LLM + 4 LangChain agents (`create_agent`) |
| [`travel_planner/graph.py`](travel_planner/graph.py) | Shared memory, the steps (nodes), the edges, human approval |
| [`main.py`](main.py) | Terminal: runs the graph with streaming, asks for approval |
| [`app.py`](app.py) | Web page: live diagram, each step's tool calls, approval popup |

## Run it

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env            # put your Groq key in .env
python main.py                    # terminal
streamlit run app.py              # web page: http://localhost:8501
```

## Choose the LLM: Groq or Google Gemini

Pick **🧠 LLM model** in the top-right corner of the web page, or run `python main.py gemini` in the terminal.
The choice is saved in the shared memory (`model`), and `ask_agent()` uses the agents built for that model
(`get_agents()` in `agents.py`). LangChain gives every chat model the same interface, so only `make_llm()`
knows which provider is used; the agents, tools and graph don't change.

Gemini's free plan allows 5 requests per minute, so Gemini calls are spaced out (a run takes about 3 minutes).
With a paid plan, raise `GEMINI_REQUESTS_PER_MINUTE` in `.env`.

## LangSmith (tracing)

If `LANGSMITH_API_KEY` is set in `.env`, every run is recorded in the LangSmith project **travel-planner**:
each step, prompt, LLM answer and tool call. A run that pauses for approval appears as two traces
(before and after the pause).

## Traces per customer (support)

Every trace carries **who** it was for, so when a customer reports a problem you can find their runs.

| Where | What |
|---|---|
| Metadata | `customer_id`, `user_id`, `thread_id`, `app_version`, `environment` (`APP_ENV` in `.env`) |
| Tags | `customer:<customer_id>`, `env:<environment>` |
| Trace ID | shown on the web page, printed in the terminal, in the log line, and in every error message |

- Set centrally in `run_config()` / `new_run()` in [`observability/tracing.py`](observability/tracing.py): every run uses it.
- Only opaque ids (`cust_001`): emails, phone numbers, names or a missing id become `"unknown"`.
- Tracing never breaks the app: if LangSmith is down, the trip still completes.
- Web page: **Customer ID** in the sidebar. Terminal: `python main.py --customer cust_001 --user u_42`.
- Test: `python -m observability.send_test_request` plans a trip as `cust_test_001`, prints the trace id,
  and checks the trace in LangSmith.

**Sensitive data is masked before it is sent.** `PII_RULES` in [`observability/tracing.py`](observability/tracing.py)
replace emails, phone numbers, PAN, Aadhaar, card and passport numbers (and API keys) with `<email>`, `<phone>`, ...
in every prompt, answer, tool call, error and metadata. Everything else stays as it is. The masking runs on this
machine (LangSmith's `anonymizer`), so the real values never reach LangSmith. Names and addresses can't be found
with patterns; they would need an NER tool such as Microsoft Presidio. Masking LangSmith does not hide data from
the LLM provider: keep PII out of prompts where you can.

**Find a customer's traces in LangSmith:** Tracing Projects → **travel-planner** → **+ Filter** → **Tags** →
`customer:cust_test_001`, or **Metadata** → `customer_id` = `cust_test_001`.
**Find the trace a customer quoted:** filter by their tag as above, then open the run whose ID matches the
Trace ID (the run's ID is shown in its details panel).

## Lessons from this project
- **Code does the maths, the LLM decides.** The route and the per-night limit come from the tool's exact numbers.
- **Agents talk only through shared memory.** The Hotel agent never calls the Flight agent; each step reads what
  the earlier steps wrote.
