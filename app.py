"""Web UI for the travel planner.   Run:  streamlit run app.py

The agents are NOT changed for the UI:
  - team.stream() runs the graph and gives us each agent's result as soon as that agent finishes
  - the agents' print() output (tool calls and LLM decisions) is captured and shown under each step
  - when the graph PAUSES at interrupt() (human in the loop), a popup shows Approve / Reject,
    and we resume the same paused graph with Command(resume=answer)
"""

import io
import time
import uuid
from contextlib import redirect_stdout

import streamlit as st
from langgraph.types import Command

from travel_planner.graph import build_graph

st.set_page_config(page_title="Multi-Agent Travel Planner", page_icon="✈️", layout="wide")

STEPS = {  # node name -> label shown on the page
    "flight_agent": "✈️ Flight agent",
    "hotel_agent": "🏨 Hotel agent",
    "budget_agent": "💰 Budget agent",
    "human_approval": "🙋 Human approval",
    "itinerary_agent": "🗺️ Itinerary agent",
}

# Streamlit re-runs this whole script on every click, so anything that must survive a click
# (the paused graph, its thread_id, the steps so far) lives in st.session_state.
ss = st.session_state
for key, value in {"steps": [], "memory": {}, "pending": None, "finished": False, "action": None,
                   "deadline": None, "timed_out": False}.items():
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
        START -> flight_agent -> hotel_agent -> budget_agent;
        budget_agent -> human_approval [label="within budget"];
        budget_agent -> hotel_agent [label="over budget", color=red, fontcolor=red];
        human_approval -> itinerary_agent [label="approved", color=darkgreen, fontcolor=darkgreen];
        human_approval -> END [label="rejected", color=red, fontcolor=red];
        itinerary_agent -> END;
    }}"""


def show_step(step: dict) -> None:
    with st.container(border=True):
        st.markdown(f"#### {step['title']}")
        st.code(step["log"] or "(no output)", language=None)
        st.markdown("**Wrote to shared memory:**")
        st.json(step["changes"], expanded=False)


def run_graph(graph_input) -> None:
    """Run (or resume) the graph, showing each step as it finishes, until it ends or pauses."""
    log = io.StringIO()
    with redirect_stdout(log), st.spinner("The agents are working..."):
        for update in ss.team.stream(graph_input, ss.config, stream_mode="updates"):
            for node, changes in update.items():
                if node == "__interrupt__":                 # the graph PAUSED: it's waiting for the human
                    ss.pending = changes[0].value           # the question sent by interrupt()
                    ss.deadline = time.time() + ss.pending["timeout_seconds"]   # when to auto-reject
                    continue
                ss.memory.update(changes)                   # same merge LangGraph does
                tries = 1 + sum(s["node"] == node for s in ss.steps)
                step = {"node": node, "title": STEPS[node] + (f" (try {tries})" if tries > 1 else ""),
                        "log": log.getvalue().strip(), "changes": changes}
                log.seek(0), log.truncate()                 # clear for the next agent
                ss.steps.append(step)
                show_step(step)
    ss.finished = ss.pending is None


# ---------------------------------------------------------------- button actions
def start(trip: dict) -> None:
    ss.team = build_graph()
    ss.config = {"configurable": {"thread_id": str(uuid.uuid4())}}   # a new saved conversation
    ss.steps, ss.memory, ss.pending, ss.finished, ss.timed_out = [], dict(trip), None, False, False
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
    st.markdown(f"- ✈️ **Flights:** {p['flights']['outbound']} + {p['flights']['return']} "
                f"(₹{p['flights']['total']:,})\n"
                f"- 🏨 **Hotel:** {p['hotel']['name']} (₹{p['hotel']['price_per_night']:,}/night)\n"
                f"- 💰 **Total:** ₹{p['total_cost']:,} of ₹{p['budget']:,} budget")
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
st.title("✈️ Multi-Agent Travel Planner")
st.caption("4 AI agents (LangGraph + Groq) and **you** plan a trip together, sharing one memory: `TripState`")

c1, c2, c3, c4 = st.columns(4)
from_city = c1.selectbox("From", ["Bengaluru", "Delhi"])
to_city = c2.selectbox("To", ["Delhi", "Bengaluru"])
days = c3.number_input("Days", min_value=2, max_value=7, value=3)
budget = c4.number_input("Budget (₹)", min_value=5000, max_value=200000, value=35000, step=1000)
trip = {"from_city": from_city, "to_city": to_city, "days": int(days), "budget": int(budget)}
st.button("▶ Plan my trip", type="primary", on_click=start, args=(trip,), disabled=from_city == to_city)

st.graphviz_chart(flow_diagram())

if ss.steps or ss.action:
    st.subheader("What the agents did")
for step in ss.steps:                      # everything that already happened
    show_step(step)

if ss.action is not None:                  # a button was clicked: run / resume the graph now
    graph_input, ss.action = ss.action, None
    run_graph(graph_input)
    st.rerun()                             # redraw the page with the new state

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
