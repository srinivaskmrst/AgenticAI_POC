"""Web UI for the travel planner.   Run:  streamlit run app.py

The agents are NOT changed for the UI:
  - team.stream() runs the graph and gives us each agent's result as soon as that agent finishes
  - the agents' print() output (tool calls and LLM decisions) is captured and shown under each step
  - when the graph PAUSES at interrupt() (human in the loop), a popup shows Approve / Reject,
    and we resume the same paused graph with Command(resume=answer)
"""

from dotenv import load_dotenv

load_dotenv()  # load .env (API keys, LANGSMITH_*) before any LangChain / LangSmith import

import io  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from contextlib import redirect_stdout  # noqa: E402

import streamlit as st  # noqa: E402
from langgraph.types import Command  # noqa: E402

from observability.evaluators import evaluate_online  # noqa: E402
from observability.tracing import log, new_run, run_config, send_feedback  # noqa: E402
from travel_planner.agents import MODELS  # noqa: E402
from travel_planner.graph import build_graph  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="Multi-Agent Travel Planner", page_icon="✈️", layout="wide")

STEPS = {  # node name -> label shown on the page
    "flight_step": "✈️ Flight agent",
    "hotel_step": "🏨 Hotel agent",
    "budget_step": "💰 Budget agent",
    "human_approval": "🙋 Human approval",
    "itinerary_step": "🗺️ Itinerary agent",
}

# Streamlit re-runs this whole script on every click, so anything that must survive a click
# (the paused graph, its thread_id, the steps so far) lives in st.session_state.
ss = st.session_state
for key, value in {"steps": [], "memory": {}, "pending": None, "finished": False, "action": None,
                   "deadline": None, "timed_out": False, "last_run_id": None, "evaluation": None,
                   "feedback_sent": False, "error": None}.items():
    ss.setdefault(key, value)


# ---------------------------------------------------------------- helpers
def flow_diagram() -> str:
    """The graph as a diagram. Finished nodes are green; the human node is yellow while it waits for you."""
    done = {s["node"] for s in ss.steps}

    def node(name):
        colour = "palegreen" if name in done else "white"
        if name == "human_approval" and ss.pending:
            colour = "gold"
        return f'{name} [label="{STEPS[name]}", style="filled,rounded", shape=box, fillcolor={colour}];'

    return f"""digraph {{
        rankdir=LR; node [fontname="Segoe UI"]; edge [fontname="Segoe UI", fontsize=10];
        START [shape=circle]; END [shape=doublecircle];
        {" ".join(node(n) for n in STEPS)}
        START -> flight_step -> hotel_step -> budget_step;
        budget_step -> human_approval [label="within budget"];
        budget_step -> hotel_step [label="over budget", color=red, fontcolor=red];
        human_approval -> itinerary_step [label="approved", color=darkgreen, fontcolor=darkgreen];
        human_approval -> END [label="rejected", color=red, fontcolor=red];
        itinerary_step -> END;
    }}"""


def show_step(step: dict) -> None:
    with st.container(border=True):
        st.markdown(f"#### {step['title']}")
        st.code(step["log"] or "(no output)", language=None)
        st.markdown("**Wrote to shared memory:**")
        st.json(step["changes"], expanded=False)


def run_graph(graph_input) -> None:
    """Run (or resume) the graph, showing each step as it finishes, until it ends or pauses."""
    output = io.StringIO()
    run_cfg = new_run(ss.config)                        # each start/resume is its own run in LangSmith
    ss.last_run_id = run_cfg["run_id"]                  # = its trace id; scores and feedback go to this run
    try:
        stream_steps(graph_input, run_cfg, output)
    except Exception as error:                          # show the customer a trace id they can quote
        log.exception("trip run failed  trace_id=%s", ss.last_run_id)
        ss.pending, ss.finished = None, False
        ss.error = f"Sorry, something went wrong ({type(error).__name__}). " \
                   f"Please quote Trace ID `{ss.last_run_id}` when reporting this problem."
        return
    log.info("trip run finished trace_id=%s paused_for_approval=%s", ss.last_run_id, ss.pending is not None)
    ss.finished = ss.pending is None


def stream_steps(graph_input, run_cfg: dict, output: io.StringIO) -> None:
    with redirect_stdout(output), st.spinner("The agents are working..."):
        for update in ss.team.stream(graph_input, run_cfg, stream_mode="updates"):
            for node, changes in update.items():
                if node == "__interrupt__":                 # the graph PAUSED: it's waiting for the human
                    ss.pending = changes[0].value           # the question sent by interrupt()
                    ss.deadline = time.time() + ss.pending["timeout_seconds"]   # when to auto-reject
                    continue
                ss.memory.update(changes)                   # same merge LangGraph does
                tries = 1 + sum(s["node"] == node for s in ss.steps)
                step = {"node": node, "title": STEPS[node] + (f" (try {tries})" if tries > 1 else ""),
                        "log": output.getvalue().strip(), "changes": changes}
                output.seek(0), output.truncate()           # clear for the next agent
                ss.steps.append(step)
                show_step(step)


# ---------------------------------------------------------------- button actions
def start(trip: dict, customer_id: str, user_id: str) -> None:
    ss.team = build_graph()
    # a new saved conversation (thread_id) + LangSmith metadata and tags (customer, user, env, version)
    ss.config = run_config(trip, source="web", customer_id=customer_id, user_id=user_id)
    ss.steps, ss.memory, ss.pending, ss.finished, ss.timed_out = [], dict(trip), None, False, False
    ss.last_run_id, ss.evaluation, ss.feedback_sent, ss.error = None, None, False, None
    ss.action = trip                                                 # start with the trip


def answer(approved: bool, timed_out: bool = False) -> None:
    ss.pending, ss.timed_out = None, timed_out
    # resume the paused graph with the human's answer (or the automatic rejection)
    ss.action = Command(resume={"approved": approved, "timed_out": timed_out})


@st.fragment(run_every=1)               # this small part of the page refreshes every second
def countdown() -> None:
    seconds_left = int(ss.deadline - time.time())
    if seconds_left <= 0:               # time is up: reject automatically
        answer(False, timed_out=True)
        st.rerun()                      # rerun the whole page: closes the popup, resumes the graph
    st.info(f"⏸️ The agents are paused, waiting for your approval. "
            f"⏰ Auto-reject in **{seconds_left} seconds**.")


@st.dialog("🙋 Approval needed", dismissible=False)    # a popup; it can only be closed with a button
def approval_popup(p: dict) -> None:
    st.markdown(f"**{p['question']}**")
    st.markdown(f"**✈️ Flights**\n\n{p['flight_plan']}")
    st.markdown(f"**🏨 Hotel**\n\n{p['hotel_plan']}")
    st.markdown(f"**💰 Total:** ₹{p['total_cost']:,} of ₹{p['budget']:,} budget")
    st.caption(f"⏰ If you don't answer by {time.strftime('%H:%M:%S', time.localtime(ss.deadline))} "
               f"({p['timeout_seconds']} seconds), the trip is rejected automatically.")
    b1, b2 = st.columns(2)
    if b1.button("✅ Approve", type="primary", width="stretch"):
        answer(True)
        st.rerun()                         # closes the popup and resumes the graph
    if b2.button("❌ Reject", width="stretch"):
        answer(False)
        st.rerun()


# ---------------------------------------------------------------- page
title_col, model_col = st.columns([4, 1])
title_col.title("✈️ Multi-Agent Travel Planner")
model_label = model_col.selectbox("🧠 LLM model", list(MODELS))   # top-right corner: Groq or Google Gemini
st.caption(f"AI agents (LangChain + LangGraph + **{model_label}**) and **you** plan a trip together, "
           f"sharing one memory: `TripState`")

c1, c2, c3, c4 = st.columns(4)
from_city = c1.selectbox("From", ["Bengaluru", "Delhi"])
to_city = c2.selectbox("To", ["Delhi", "Bengaluru"])
days = c3.number_input("Days", min_value=2, max_value=7, value=3)
budget = c4.number_input("Budget (₹)", min_value=5000, max_value=200000, value=35000, step=1000)
trip = {"from_city": from_city, "to_city": to_city, "days": int(days), "budget": int(budget),
        "model": MODELS[model_label]}                           # the agents read this to pick their LLM
# Who is planning: opaque ids only (in a real app these come from the login, not from a text box)
customer_id = st.sidebar.text_input("Customer ID", "cust_demo_001", help="e.g. cust_001: never a name or email")
user_id = st.sidebar.text_input("User ID (optional)", "")

st.button("▶ Plan my trip", type="primary", on_click=start, args=(trip, customer_id, user_id),
          disabled=from_city == to_city)

st.graphviz_chart(flow_diagram())

if ss.steps or ss.action:
    st.subheader("What the agents did")
for step in ss.steps:                      # everything that already happened
    show_step(step)

if ss.action is not None:                  # a button was clicked: run / resume the graph now
    graph_input, ss.action = ss.action, None
    run_graph(graph_input)
    st.rerun()                             # redraw the page with the new state

if ss.error:                               # a run failed: show the trace id to quote
    st.error(ss.error)

if ss.pending:                             # HUMAN IN THE LOOP: the graph is paused → show the popup
    countdown()
    approval_popup(ss.pending)

if ss.finished:
    st.divider()
    if ss.memory.get("approved"):
        st.subheader("📋 Final plan")
        st.markdown(ss.memory["itinerary"])
    elif ss.timed_out:
        st.error("⏰ No answer in time: the trip was rejected automatically. No itinerary was created.")
    else:
        st.error("🛑 You rejected the trip plan. The agents stopped; no itinerary was created.")
    with st.expander("🧠 Final shared memory (TripState)"):
        st.json(ss.memory)

    # ONLINE EVALUATION: grade the plan automatically (once); scores are attached to the run in LangSmith
    if ss.memory.get("itinerary"):
        if ss.evaluation is None:
            with st.spinner("🧪 Evaluating the plan..."):
                try:
                    ss.evaluation = evaluate_online(ss.last_run_id, ss.memory)
                except Exception as error:      # grading must never break the page
                    log.warning("online evaluation failed for trace_id=%s: %s", ss.last_run_id, error)
                    ss.evaluation = []
        with st.expander(f"🧪 Online evaluation: {sum(r['score'] for r in ss.evaluation)}/{len(ss.evaluation)} "
                         f"checks passed (saved in LangSmith)"):
            for r in ss.evaluation:
                st.markdown(f"{'✅' if r['score'] else '❌'} **{r['key']}**: {r['comment']}")

    st.caption(f"🔎 Trace ID: `{ss.last_run_id}` (quote this when reporting a problem)")

    # USER FEEDBACK: thumbs up / down + comment, saved on the run in LangSmith
    st.markdown("**Was this helpful?**")
    if ss.feedback_sent:
        st.success("Thanks! Your feedback was saved in LangSmith.")
    else:
        thumbs = st.feedback("thumbs", key="thumbs")      # 0 = 👎, 1 = 👍
        comment = st.text_input("Comment (optional)", key="comment")
        if st.button("Send feedback", disabled=thumbs is None):
            send_feedback(ss.last_run_id, "user_feedback", thumbs, comment or None)
            ss.feedback_sent = True
            st.rerun()
