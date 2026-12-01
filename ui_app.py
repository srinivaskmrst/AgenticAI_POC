"""Web UI for the multi-agent demo: type a prompt and watch the agents work live.

Run:
    streamlit run ui_app.py
"""

import queue
import threading
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agents.base import MODEL  # noqa: E402
from multi_agent import events  # noqa: E402
from multi_agent.graph import build_graph  # noqa: E402
from multi_agent.setup_data import DB_PATH, DOCS_DIR, setup  # noqa: E402
from multi_agent.tools import run_sql  # noqa: E402

st.set_page_config(page_title="Multi-Agent AI - Live", page_icon="🤖", layout="wide")
if not DB_PATH.exists():
    setup(verbose=False)

SAMPLES = [
    "Compare our Q3 sales with the market trend and write a short report.",
    "Which region performed worst in Q3 and what could explain it?",
    "Summarise our sales trend from Q1 to Q3 by region.",
    "How did the North region grow this year, and is it beating the market?",
]

AGENTS = {  # name -> (icon, colour)
    "You": ("🧑", "#38bdf8"),
    "Orchestrator": ("🧭", "#2dd4bf"),
    "Research agent": ("🔎", "#a78bfa"),
    "Data agent": ("📊", "#a78bfa"),
    "Writer agent": ("✍️", "#a78bfa"),
    "Reviewer": ("✅", "#fbbf24"),
    "Final answer": ("🏁", "#4ade80"),
}
TOOL_LABEL = {"run_sql": "Running SQL on the company database",
              "search_files": "Searching our documents",
              "calculator": "Calculating"}

# ---------------------------------------------------------------- styles
st.markdown("""
<style>
.flow {display:flex; align-items:center; gap:10px; padding:18px; border-radius:16px;
       background:#0c2647; margin-bottom:8px; overflow-x:auto;}
.node {min-width:130px; padding:10px 12px; border-radius:12px; border:2px solid #3b5b85;
       background:#10335c; color:#e6eef7; text-align:center; transition:all .3s;}
.node .t {font-weight:700; font-size:15px;}
.node .s {font-size:12px; font-style:italic; color:#a8c7e8; margin-top:4px; min-height:16px;}
.node.active {border-color:var(--c); box-shadow:0 0 18px var(--c); animation:pulse 1.2s infinite;}
.node.done {border-color:#4ade80;}
.node.fail {border-color:#f87171;}
.arrow {color:#7cc4f5; font-size:22px;}
.stack {display:flex; flex-direction:column; gap:8px;}
.loop {color:#fb923c; font-size:13px; text-align:center; margin-top:-2px;}
@keyframes pulse {50% {box-shadow:0 0 4px var(--c);}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- flow diagram
def new_flow():
    return {name: {"state": "idle", "status": ""} for name in AGENTS}


def update_flow(flow, ev):
    kind, agent = ev["kind"], ev.get("agent", "")
    if kind == "agent_start" and agent in flow:
        flow[agent] = {"state": "active", "status": "working…"}
        if agent == "Orchestrator" and ev.get("round", 1):
            flow["You"] = {"state": "done", "status": "asked"}
    elif kind == "round" and ev["round"] > 1:
        flow["Orchestrator"] = {"state": "active", "status": f"round {ev['round']}: re-planning"}
    elif kind == "plan":
        n = len(ev["tasks"])
        flow["Orchestrator"] = {"state": "done", "status": f"{n} task(s) assigned" if n else "re-write only"}
    elif kind == "tool_call":
        flow[agent]["status"] = TOOL_LABEL.get(ev["tool"], ev["tool"]) + "…"
    elif kind == "agent_result":
        flow[agent] = {"state": "done", "status": "✓ done"}
    elif kind == "draft":
        flow["Writer agent"] = {"state": "done", "status": f"✓ draft {ev['round']}"}
    elif kind == "review":
        flow["Reviewer"] = ({"state": "done", "status": "✓ approved"} if ev["approved"]
                            else {"state": "fail", "status": "✗ needs fixing"})
    elif kind == "final":
        flow["Final answer"] = {"state": "done", "status": "✓ delivered"}


def flow_html(flow) -> str:
    def node(name):
        icon, colour = AGENTS[name]
        f = flow[name]
        return (f'<div class="node {f["state"]}" style="--c:{colour}"><div class="t">{icon} {name}</div>'
                f'<div class="s">{f["status"]}</div></div>')
    arrow = '<div class="arrow">➜</div>'
    loop = ('<div class="loop">↻ “No” from the Reviewer sends work back to the Orchestrator</div>')
    return (f'<div class="flow">{node("You")}{arrow}{node("Orchestrator")}{arrow}'
            f'<div class="stack">{node("Research agent")}{node("Data agent")}</div>{arrow}'
            f'{node("Writer agent")}{arrow}{node("Reviewer")}{arrow}{node("Final answer")}</div>{loop}')


# ---------------------------------------------------------------- event log
def sql_table(output: str):
    lines = output.strip().splitlines()
    if len(lines) < 2 or " | " not in lines[0]:
        return None
    return pd.DataFrame([l.split(" | ") for l in lines[1:]], columns=lines[0].split(" | "))


def label(agent: str) -> str:
    icon, colour = AGENTS.get(agent, ("•", "#ccc"))
    return f'<span style="color:{colour};font-weight:700">{icon} {agent}</span>'


def render_event(ev):
    kind, agent = ev["kind"], ev.get("agent", "")
    if kind == "round":
        st.markdown(f"### Round {ev['round']}")
    elif kind == "plan":
        with st.container(border=True):
            st.markdown(f"{label('Orchestrator')} · plan", unsafe_allow_html=True)
            st.caption(ev["thinking"])
            if ev["tasks"]:
                st.table(pd.DataFrame(ev["tasks"]).rename(columns={"agent": "assigned to", "task": "task"}))
            else:
                st.write("No new data needed: sending the draft straight back to the Writer.")
    elif kind == "agent_start" and agent not in ("Orchestrator",):
        st.markdown(f"{label(agent)} started: *{ev['task']}*", unsafe_allow_html=True)
    elif kind == "tool_call":
        tool, args = ev["tool"], ev["args"]
        st.markdown(f"{label(agent)} → **{TOOL_LABEL.get(tool, tool)}**", unsafe_allow_html=True)
        value = next(iter(args.values()), "")
        st.code(value, language="sql" if tool == "run_sql" else None)
    elif kind == "tool_result":
        table = sql_table(ev["output"]) if ev["tool"] == "run_sql" else None
        with st.expander(f"Result of {ev['tool']} ({agent})", expanded=True):
            if table is not None:
                st.dataframe(table, hide_index=True, width="stretch")
            else:
                st.text(ev["output"])
    elif kind == "agent_result":
        with st.container(border=True):
            st.markdown(f"{label(agent)} · findings added to shared memory", unsafe_allow_html=True)
            st.markdown(ev["result"])
    elif kind == "draft":
        with st.expander(f"✍️ Writer agent · draft {ev['round']}", expanded=False):
            st.markdown(ev["draft"])
    elif kind == "review":
        (st.success if ev["approved"] else st.error)(
            f"**Reviewer: {'YES, approved' if ev['approved'] else 'NO, needs fixing'}**\n\n{ev['feedback']}")
    elif kind == "notice":
        st.caption(f"⏳ {ev['message']}")
    elif kind == "error":
        st.error(f"Error: {ev['message']}")


def render_final(ev, seconds, all_events):
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Rounds", ev["rounds"])
    c2.metric("Tool calls", sum(e["kind"] == "tool_call" for e in all_events))
    c3.metric("Time", f"{seconds:.0f}s")
    with st.container(border=True):
        st.markdown(f"## {AGENTS['Final answer'][0]} Final answer")
        st.markdown(ev["answer"])
    with st.expander("🧠 Shared memory (notes every agent read and wrote)"):
        for note in ev["memory"]:
            st.markdown(f"- {note}")


# ---------------------------------------------------------------- sidebar
def use_sample(text):
    st.session_state.prompt = text


with st.sidebar:
    st.header("⚙️ Setup")
    st.write(f"**LLM:** Groq · `{MODEL}`")
    st.write("**Framework:** LangGraph")
    st.subheader("Try a sample prompt")
    for s in SAMPLES:
        st.button(s, on_click=use_sample, args=(s,), width="stretch")
    st.subheader("Data the agents can use")
    with st.expander("📊 Company database: sales"):
        st.dataframe(sql_table(run_sql("SELECT quarter, region, amount FROM sales ORDER BY quarter, region")),
                     hide_index=True, width="stretch")
    for doc in sorted(DOCS_DIR.glob("*.md")):
        with st.expander(f"📄 {doc.name}"):
            st.markdown(doc.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- main page
st.title("🤖 Multi-Agent AI: watch the team work")
st.caption("Orchestrator plans → Research & Data agents extract data in parallel → Writer drafts → "
           "Reviewer checks (and sends it back if needed) → Final answer")

prompt = st.text_area("Your request", key="prompt", height=80,
                      placeholder="e.g. Compare our Q3 sales with the market trend and write a short report.")
run = st.button("▶ Run the agents", type="primary")
if run and not prompt.strip():
    st.warning("Please type a request first.")
    run = False

flow_box = st.empty()
log_col, = st.columns(1)

if run:
    flow = new_flow()
    flow["You"] = {"state": "active", "status": "asking…"}
    flow_box.markdown(flow_html(flow), unsafe_allow_html=True)
    history, q = [], queue.Queue()

    def worker():
        events.subscribe(q.put)
        try:
            build_graph().invoke({"request": prompt, "memory": [f"Request: {prompt}"]}, {"recursion_limit": 50})
        except Exception as exc:  # show errors in the UI instead of crashing
            q.put({"kind": "error", "agent": "System", "message": str(exc)})
        finally:
            events.unsubscribe(q.put)
            q.put({"kind": "done"})

    start = time.time()
    threading.Thread(target=worker, daemon=True).start()
    with log_col:
        with st.spinner("Agents are working…"):
            while (ev := q.get())["kind"] != "done":
                history.append(ev)
                update_flow(flow, ev)
                flow_box.markdown(flow_html(flow), unsafe_allow_html=True)
                if ev["kind"] == "final":
                    render_final(ev, time.time() - start, history)
                else:
                    render_event(ev)
    st.session_state.last_run = {"events": history, "flow": flow, "seconds": time.time() - start}

elif "last_run" in st.session_state:  # page re-rendered (e.g. a click): show the previous run again
    last = st.session_state.last_run
    flow_box.markdown(flow_html(last["flow"]), unsafe_allow_html=True)
    with log_col:
        for ev in last["events"]:
            if ev["kind"] == "final":
                render_final(ev, last["seconds"], last["events"])
            else:
                render_event(ev)
else:
    flow_box.markdown(flow_html(new_flow()), unsafe_allow_html=True)
