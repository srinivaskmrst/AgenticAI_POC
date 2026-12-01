"""Travel planner: multi-agent AI demo (web UI).

    streamlit run app.py
"""

import queue
import threading

import pandas as pd
import streamlit as st

from travel_planner import events
from travel_planner.graph import run_trip
from travel_planner.llm import MODEL
from travel_planner.tools import DATA_SOURCE

st.set_page_config(page_title="Agentic AI · Travel Planner", page_icon="✈️", layout="wide")

BOXES = {  # box name -> (icon, colour)
    "Goal": ("🎯", "#38bdf8"), "Planner": ("🧭", "#818cf8"),
    "Calendar agent": ("📅", "#2dd4bf"), "Flight agent": ("✈️", "#2dd4bf"),
    "Hotel agent": ("🏨", "#2dd4bf"), "Budget agent": ("💰", "#2dd4bf"),
    "World watch": ("🌍", "#fbbf24"), "Goal achieved": ("🏁", "#4ade80"),
}

st.markdown("""<style>
.flow{display:flex;align-items:center;gap:10px;background:#0c2647;padding:16px;border-radius:14px;overflow-x:auto}
.box{min-width:120px;padding:10px;border-radius:12px;border:2px solid #34507a;background:#10335c;color:#e6eef7;text-align:center}
.box b{font-size:14px}.box div{font-size:12px;color:#a8c7e8;font-style:italic;min-height:15px;margin-top:3px}
.box.active{border-color:var(--c);box-shadow:0 0 16px var(--c)}
.box.done{border-color:#4ade80}.box.alert{border-color:#f87171;box-shadow:0 0 14px #f87171}
.stack{display:flex;flex-direction:column;gap:6px}.arr{color:#7cc4f5;font-size:20px}
.loop{color:#fb923c;font-size:13px;text-align:center;margin:4px 0 10px}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- flow diagram
def flow_html(boxes: dict) -> str:
    def box(name):
        icon, colour = BOXES[name]
        state, status = boxes.get(name, ("", "idle"))
        return f'<div class="box {state}" style="--c:{colour}"><b>{icon} {name}</b><div>{status}</div></div>'
    arr = '<div class="arr">➜</div>'
    agents = "".join(box(n) for n in ("Calendar agent", "Flight agent", "Hotel agent", "Budget agent"))
    return (f'<div class="flow">{box("Goal")}{arr}{box("Planner")}{arr}<div class="stack">{agents}</div>'
            f'{arr}{box("World watch")}{arr}{box("Goal achieved")}</div>'
            '<div class="loop">↻ The Planner re-plans by itself when the budget breaks or the world changes</div>')


def update_boxes(boxes: dict, ev: dict) -> None:
    kind, agent = ev["kind"], ev["agent"]
    if agent not in BOXES:
        return
    if kind == "start":
        boxes[agent] = ("active", f"round {ev['round']}" if agent == "Planner" else "working…")
        boxes["Goal"] = ("done", "given")
    elif kind == "tool":
        boxes[agent] = ("active", f"calling {ev['tool']}…")
    elif kind == "decision":
        bad = agent == "Budget agent" and not ev["data"]["within_budget"]
        boxes[agent] = ("alert", "✗ over budget") if bad else ("done", "✓ done")
    elif kind == "world":
        boxes[agent] = ("alert", "⚠ flight cancelled!") if ev["changed"] else ("done", "✓ no changes")
    elif kind == "final":
        boxes[agent] = ("done", "✓ trip planned")


# ---------------------------------------------------------------- activity log
def render(ev: dict) -> None:
    kind, agent = ev["kind"], ev["agent"]
    icon = BOXES.get(agent, ("•", ""))[0]
    if kind == "start" and agent == "Planner":
        st.markdown(f"#### Round {ev['round']}")
    if kind == "start" and ev.get("task"):
        st.markdown(f"{icon} **{agent}** got a task: *{ev['task']}*")
    elif kind == "tool":
        with st.expander(f"{icon} {agent} called **{ev['tool']}** {ev['args'] or ''}", expanded=True):
            result = ev["result"]
            if isinstance(result, list) and result:
                st.dataframe(pd.DataFrame(result), hide_index=True)
            elif isinstance(result, dict):
                st.dataframe(pd.DataFrame([result]), hide_index=True)
            else:
                st.write("No results")
    elif kind == "decision":
        st.info(f"{icon} **{agent} decided:** {ev['text']}")
    elif kind == "world":
        (st.error if ev["changed"] else st.success)(f"🌍 **The world:** {ev['text']}")
    elif kind == "notice":
        st.caption(f"⏳ {ev['text']}")
    elif kind == "error":
        st.error(ev["text"])


# ---------------------------------------------------------------- page
st.title("✈️ Agentic AI: Travel Planner")
st.caption(f"A team of AI agents plans, delegates, remembers and adapts · Groq `{MODEL}` · LangGraph · "
           f"data source: **{DATA_SOURCE}**")

goal = st.text_input("One big goal", "Plan my 3-day Delhi business trip under ₹40,000.")
simulate = st.checkbox("🌍 Simulate the world changing (the day-1 flight gets cancelled)", value=True)
run = st.button("▶ Plan my trip", type="primary")

flow_box = st.empty()
log_col, memory_col = st.columns([3, 2])
memory_col.markdown("#### 🧠 Shared memory")
memory_box = memory_col.empty()

if not run:
    flow_box.markdown(flow_html({}), unsafe_allow_html=True)
    memory_box.caption("Agents write their results here, so every other agent can use them.")
else:
    boxes, notes, q = {}, [], queue.Queue()

    def worker():
        events.subscribe(q.put)
        try:
            run_trip(goal, simulate_disruption=simulate)
        except Exception as exc:
            q.put({"kind": "error", "agent": "", "text": f"Error: {exc}"})
        finally:
            events.unsubscribe(q.put)
            q.put({"kind": "done", "agent": ""})

    threading.Thread(target=worker, daemon=True).start()
    with log_col, st.spinner("The agents are working…"):
        while (ev := q.get())["kind"] != "done":
            update_boxes(boxes, ev)
            flow_box.markdown(flow_html(boxes), unsafe_allow_html=True)
            if ev["kind"] == "memory":
                notes.append(f"**{ev['agent']}:** {ev['text']}")
                memory_box.markdown("\n".join(f"{i}. {n}" for i, n in enumerate(notes, 1)))
            elif ev["kind"] == "final":
                st.divider()
                st.success(f"🏁 Goal achieved in {ev['rounds']} round(s)")
                st.markdown(ev["itinerary"])
            else:
                render(ev)
