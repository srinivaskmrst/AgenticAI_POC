"""The agents from the diagram, written as LangGraph nodes.

  Orchestrator  - plans the request into tasks and assigns them (round 2+: re-assigns only what's missing)
  Research agent- web search + search our files
  Data agent    - company database (SQL) + calculator
  Writer agent  - turns the shared notes into a report
  Reviewer      - checks the draft: approved, or sends notes back to the Orchestrator
  Shared memory - the `memory` list in the state; every agent reads it and adds notes to it
"""

import json
import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field
from rich.panel import Panel

from agents.base import ask, ask_structured, assistant_turn, chat, console
from multi_agent import tools as T
from multi_agent.events import emit
from agents import base as llm_base

llm_base.on_notice = lambda text: emit("notice", "", message=text)  # e.g. rate-limit waits -> UI

MAX_ROUNDS = 3

# Colours match the diagram
TEAL, PURPLE, YELLOW, GREEN, ORANGE = "#2dd4bf", "#a78bfa", "#fbbf24", "#4ade80", "#fb923c"


# =================== Shared state (the team's memory) ===================
class TeamState(TypedDict, total=False):
    request: str                                  # what the user asked
    plan: list[dict]                              # current tasks from the orchestrator
    memory: Annotated[list[str], operator.add]    # shared notes; agents append, never overwrite
    draft: str
    review: dict
    round: int


class WorkerInput(TypedDict):                     # what the orchestrator sends to one specialist
    request: str
    task: str
    memory: list[str]


def show_memory(memory: list[str]) -> str:
    return "\n".join(f"- {m}" for m in memory) if memory else "(empty)"


# =================== Structured outputs ===================
class Task(BaseModel):
    agent: Literal["research", "data"] = Field(description="research = market/outside info and our documents; data = our sales numbers")
    task: str = Field(description="Clear, self-contained instruction for that agent")


class Plan(BaseModel):
    thinking: str = Field(description="One or two sentences: how you split the work")
    tasks: list[Task] = Field(description="Tasks to run now (in parallel). Empty if only the writing must change.")


class Review(BaseModel):
    approved: bool
    feedback: str = Field(description="If not approved: exactly what is missing or wrong. If approved: a short confirmation.")


# =================== 1. Orchestrator ===================
ORCH_SYSTEM = """You are the Orchestrator (team lead) of a multi-agent team. You never do the detailed work yourself.
Your specialists:
- research: finds outside/market information and searches our internal documents
- data: queries our company sales database and calculates exact numbers
A writer agent will turn the results into the report afterwards, so do not create writing tasks.
Use the "Data available" section to resolve vague terms (e.g. "Q3" = the latest Q3 in the database)
and write exact quarter names like '2026-Q3' in every task. Never assume other years.
For growth comparisons, ask the data agent for the previous quarter too and for growth % (overall and per region).

Round 1: break the user's request into small tasks and assign each to the right specialist (they run in parallel).
Later rounds: you get the reviewer's feedback. Re-assign ONLY the work needed to fix it; do not redo everything.
If the fix only needs re-writing (no new facts), return an empty task list."""


def orchestrator(state: TeamState) -> TeamState:
    rnd = state.get("round", 0) + 1
    console.rule(f"[bold {TEAL}]Round {rnd}")
    console.print(f"[bold {TEAL}]Orchestrator[/] is planning...")
    emit("round", "Orchestrator", round=rnd)
    emit("agent_start", "Orchestrator", task="Planning the work")

    prompt = (f"User request: {state['request']}\n\n{T.data_catalog()}\n\n"
              f"Shared notes so far:\n{show_memory(state.get('memory', []))}")
    if state.get("review"):
        prompt += f"\n\nReviewer feedback on the last draft (NOT approved):\n{state['review']['feedback']}"

    plan = ask_structured(ORCH_SYSTEM, prompt, Plan)
    tasks = [t.model_dump() for t in plan.tasks]

    lines = [f"[italic]{plan.thinking}[/]"] + [f"{i}. [bold]{t['agent']}[/] -> {t['task']}" for i, t in enumerate(tasks, 1)]
    console.print(Panel("\n".join(lines) or "(no new tasks: re-write only)", title="Orchestrator plan", border_style=TEAL))
    emit("plan", "Orchestrator", round=rnd, thinking=plan.thinking, tasks=tasks)
    return {"plan": tasks, "round": rnd, "memory": [f"Round {rnd} plan: {len(tasks)} task(s)"]}


# =================== Helper: a specialist that can use tools ===================
def run_tool_agent(name: str, color: str, system: str, task_input: WorkerInput, tools: list) -> str:
    console.print(f"[bold {color}]>> {name}[/] working on: {task_input['task']}")
    emit("agent_start", name, task=task_input["task"])
    messages = [{"role": "user", "content": (
        f"Overall user request: {task_input['request']}\n\nYour task: {task_input['task']}\n\n"
        f"Shared notes from the team:\n{show_memory(task_input['memory'])}")}]

    for _ in range(10):  # agent loop: think -> use tool -> read result -> repeat
        reply = chat(system, messages, tools=tools)
        messages.append(assistant_turn(reply))
        if not reply.tool_calls:
            result = (reply.content or "").strip()
            if not result:  # small models sometimes stop silently: ask once more for the answer
                messages.append({"role": "user", "content": "Now give your final answer as bullet points."})
                continue
            console.print(Panel(result, title=f"{name} result", border_style=color))
            emit("agent_result", name, result=result)
            return result

        for call in reply.tool_calls:
            console.print(f"   [dim]{name} -> {call.function.name}({call.function.arguments})[/]")
            try:  # tool errors go back to the agent so it can fix its call
                args = json.loads(call.function.arguments)
                emit("tool_call", name, tool=call.function.name, args=args)
                output = T.HANDLERS[call.function.name](**args)
            except Exception as exc:
                output = f"Error: {exc}"
            emit("tool_result", name, tool=call.function.name, output=output)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
    return "Stopped: too many tool calls."


# =================== 2. Research agent ===================
RESEARCH_SYSTEM = """You are the Research agent. You find outside and market information.
Use search_files to search our internal documents and reports (try a few different keywords if needed).
Reply with 1-4 short factual bullet points, each with its source file. Never invent facts."""


def research_agent(task_input: WorkerInput) -> TeamState:
    result = run_tool_agent("Research agent", PURPLE, RESEARCH_SYSTEM, task_input, [T.SEARCH_FILES_TOOL])
    return {"memory": [f"Research: {result}"]}


# =================== 3. Data agent ===================
DATA_SYSTEM = """You are the Data agent, an analyst. Use run_sql to get numbers from the company database
and the calculator for every percentage or total (never do maths in your head).
Reply with 1-5 short bullet points containing the exact numbers (round percentages to 1 decimal place)."""


def data_agent(task_input: WorkerInput) -> TeamState:
    result = run_tool_agent("Data agent", PURPLE, DATA_SYSTEM, task_input, [T.RUN_SQL_TOOL, T.CALCULATOR_TOOL])
    return {"memory": [f"Data: {result}"]}


# =================== 4. Writer agent ===================
WRITER_SYSTEM = """You are the Writer agent. Write a short business report (about 120-180 words, with a title)
that answers the user's request using ONLY the facts in the shared notes.
Never invent or estimate numbers: if a number is not in the notes, leave it out. If reviewer feedback is given, fix exactly that."""


def writer_agent(state: TeamState) -> TeamState:
    console.print(f"[bold {PURPLE}]>> Writer agent[/] is writing...")
    emit("agent_start", "Writer agent", task="Writing the report")
    prompt = f"User request: {state['request']}\n\nShared notes:\n{show_memory(state['memory'])}"
    if state.get("review"):
        prompt += f"\n\nPrevious draft:\n{state['draft']}\n\nReviewer feedback to fix:\n{state['review']['feedback']}"
    draft = ask(WRITER_SYSTEM, prompt)
    console.print(Panel(draft, title=f"Draft {state['round']}", border_style=PURPLE))
    emit("draft", "Writer agent", round=state["round"], draft=draft)
    return {"draft": draft}


# =================== 5. Reviewer ===================
REVIEWER_SYSTEM = """You are the Reviewer, a strict quality checker. Check the draft against the user's request and the shared notes.
Checklist - approve ONLY if every item passes:
1. Every number in the draft appears in the shared notes (no invented numbers).
2. If the request compares us with a market trend: the draft states OUR growth rate as a % (vs the previous quarter)
   next to the market's growth %. Absolute sales totals alone are NOT a comparison.
3. If the request is about overall sales performance: it includes a breakdown by region with each region's growth %.
4. It directly answers the user's request.
Items 2 and 3 apply only when relevant to the request; do not demand extra content the user did not ask for.
If any item fails, do not approve and say exactly what data or text is missing."""


def reviewer(state: TeamState) -> TeamState:
    console.print(f"[bold {YELLOW}]>> Reviewer[/] is checking draft {state['round']}...")
    emit("agent_start", "Reviewer", task=f"Checking draft {state['round']}")
    prompt = (f"User request: {state['request']}\n\nShared notes:\n{show_memory(state['memory'])}"
              f"\n\nDraft to review:\n{state['draft']}")
    review = ask_structured(REVIEWER_SYSTEM, prompt, Review)
    verdict = "[green]YES - approved[/]" if review.approved else "[red]NO - needs fixing[/]"
    console.print(Panel(f"{verdict}\n{review.feedback}", title="Review", border_style=YELLOW))
    emit("review", "Reviewer", round=state["round"], approved=review.approved, feedback=review.feedback)
    note = "Review: approved" if review.approved else f"Review: needs fixing - {review.feedback}"
    return {"review": review.model_dump(), "memory": [note]}


# =================== 6. Final answer ===================
def final_answer(state: TeamState) -> TeamState:
    console.print(Panel(state["draft"], title="FINAL ANSWER", border_style=f"bold {GREEN}"))
    console.print(Panel(show_memory(state["memory"]), title="Shared notes (memory)", border_style=TEAL))
    emit("final", "Final answer", answer=state["draft"], memory=state["memory"], rounds=state["round"])
    return {}
