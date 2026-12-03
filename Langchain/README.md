# LangChain + LangGraph: Travel Planner

The same trip as the main project, built to show **what each library is for**.

| Library | Its job here | Where |
|---|---|---|
| **LangChain** | Builds each **agent**: the LLM (`ChatGroq`), the tools (`@tool`), and `create_agent()` | `tools.py`, `agents.py` |
| **LangGraph** | Connects the agents into a **workflow**: `StateGraph`, nodes, edges, shared state | `graph.py` |

## How it works

```
LangGraph:   START → flight_step → hotel_step → budget_step → END       (order + shared state)
                         │             │             │
LangChain:         Flight agent   Hotel agent   Budget agent             (each decides its own tool calls)
                         │             │             │
Tools:          search_flights  search_hotels  calculate_trip_cost
```

Inside each LangChain agent, `create_agent()` runs the tool-calling loop for you:
```
LLM thinks → asks to call a tool → the tool runs → LLM reads the result → ... → final answer
```
Nobody tells the Flight agent to search twice (out and back); the LLM works that out from its instructions.

## Compared with the main project (`travel_planner/`)

| | `travel_planner/` | this folder |
|---|---|---|
| Who calls the tools? | **our code** calls the functions directly | **the LLM decides** (tool calling) |
| How are agents built? | plain Python functions | LangChain `create_agent()` |
| Workflow | LangGraph | LangGraph |

## Files

| File | What's inside |
|---|---|
| [`tools.py`](tools.py) | Sample data + 3 LangChain tools (`@tool`) |
| [`agents.py`](agents.py) | The LLM + 3 agents made with `create_agent()` |
| [`graph.py`](graph.py) | The LangGraph workflow; each node hands a task to one agent |
| [`run.py`](run.py) | Runs the example |

## Run it (from the project folder)

```powershell
.\.venv\Scripts\Activate.ps1
python langchain\run.py
python langchain\run.py "Plan my 2-day Delhi trip under ₹25,000"
```

> Don't add an `__init__.py` to this folder: it would make Python treat the folder as the `langchain`
> library and break `from langchain.agents import create_agent`.
