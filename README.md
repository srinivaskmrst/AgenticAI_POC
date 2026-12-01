# Multi-Agent AI Demo

A small multi-agent system using **LangGraph** and the **Groq** API (model from `GROQ_MODEL` in `.env`, e.g. `openai/gpt-oss-20b`), with Python 3.12.

## How it works

```
                 ┌──────────────────┐
   Goal  ──────► │   Orchestrator   │  decides who works next
                 └────────┬─────────┘
          delegate_task   │   (tool call)
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
  ┌───────────┐     ┌───────────┐      ┌───────────┐
  │ Researcher│     │  Writer   │      │ Reviewer  │
  │  facts    │     │  drafts   │      │ APPROVED /│
  └───────────┘     └───────────┘      │  REVISE   │
                                       └───────────┘
```

1. The **Orchestrator** gets the goal and has one tool: `delegate_task(agent, task)`.
2. It chooses the next agent; that agent (its own system prompt and role) does the job.
3. The output returns to the Orchestrator, which decides the next step.
4. If the **Reviewer** says `REVISE`, the Orchestrator sends the draft back to the **Writer**.
5. Once it's approved, the final article is printed.

## Project layout

| File | Purpose |
|---|---|
| `main.py` | Entry point |
| `agents/base.py` | `Agent` class and the shared Groq LLM layer (chat, structured JSON, retries) |
| `agents/specialists.py` | Researcher, Writer, Reviewer definitions |
| `agents/orchestrator.py` | Orchestrator loop (delegation via tool use) |

## Setup (Windows)

```powershell
.\.venv\Scripts\Activate.ps1          # venv already created with Python 3.12
pip install -r requirements.txt       # already installed
copy .env.example .env                # then set GROQ_APIKey and GROQ_MODEL in .env
```

## Run

```powershell
python main.py
python main.py "The future of electric vehicles in India"
```

## LangGraph version (`langgraph_app.py`)

The same agents, wired as an explicit **LangGraph** state graph:

```
START → researcher → writer → reviewer ──(APPROVED / max revisions)──► END
                       ▲          │
                       └─(REVISE)─┘
```

- **State** (`ArticleState`): shared memory (topic, research, draft, feedback, approved, revisions).
- **Nodes**: each agent is a node that reads the state and returns the fields it updates.
- **Conditional edge**: `route_after_review` sends the draft back to the writer or ends the run.

```powershell
python langgraph_app.py
python langgraph_app.py "The future of electric vehicles in India"
python langgraph_app.py --graph     # print the graph as Mermaid (paste into mermaid.live)
```

**Two styles to compare in the demo:** in `main.py` the *LLM decides* the flow (orchestrator + tool calls).
In `langgraph_app.py` *you define* the flow as a graph, which is predictable and easy to visualise.

## Full diagram version (`run_multi_agent.py`), matching `Flow_Visual_Diagrams/3. Multi_Agents.html`

| Diagram box | Code (`multi_agent/agents.py`) | Tools |
|---|---|---|
| You ask | `run_multi_agent.py` | |
| Orchestrator | `orchestrator`: structured plan, re-assigns only what's missing | |
| Research agent | `research_agent` | `search_files` (data/docs) |
| Data agent | `data_agent` | `run_sql` (data/company.db, read-only), `calculator` |
| Writer agent | `writer_agent` | |
| Reviewer | `reviewer`: structured approved / feedback | |
| Feedback loop | `after_review` in `multi_agent/graph.py` (max 3 rounds) | |
| Shared notes (memory) | `memory` list in `TeamState` (append-only reducer) | |
| Final answer | `final_answer` | |

Research and Data run **in parallel** (LangGraph `Send`).

```powershell
python run_multi_agent.py                 # "Compare our Q3 sales with the market trend and write a short report."
python run_multi_agent.py --graph         # Mermaid diagram of the graph
python -m multi_agent.setup_data          # re-create the demo database and documents
```

## Web UI (`ui_app.py`)

```powershell
streamlit run ui_app.py        # opens http://localhost:8501
```

Type a request (or click a sample prompt in the sidebar) and press **Run the agents**. You'll see live:
- a flow diagram where the active agent glows (Research and Data glow at the same time)
- the Orchestrator's plan as a table
- every tool call: SQL queries with their result tables, document searches, calculations
- each agent's findings, the drafts, and the Reviewer's YES / NO
- the final answer, metrics (rounds, tool calls, time) and the shared memory

The sidebar shows the database and documents the agents can use. Agents report progress through
`multi_agent/events.py`; Groq free-tier rate limits are waited out automatically (shown as ⏳ notes).

## Ideas to extend the demo

- Add a new specialist (e.g. `translator`) in `agents/specialists.py`; the Orchestrator picks it up automatically.
- Give the Research agent a web search tool for live facts (e.g. Groq `browser_search` or a search API).
