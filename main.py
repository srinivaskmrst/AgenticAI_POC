"""Start here:  python main.py                                (Groq, customer "unknown")
               python main.py gemini                         (Google Gemini)
               python main.py --customer cust_001 --user u_42  (traces tagged "customer:cust_001")"""

from dotenv import load_dotenv

load_dotenv()  # load .env (API keys, LANGSMITH_*) before any LangChain / LangSmith import

import argparse  # noqa: E402
import logging  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

from langgraph.types import Command  # noqa: E402

from observability.evaluators import evaluate_online  # noqa: E402
from observability.tracing import log, new_run, run_config, send_feedback  # noqa: E402
from travel_planner.graph import build_graph  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # so ₹ and emoji print correctly on Windows
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

args = argparse.ArgumentParser()
args.add_argument("model", nargs="?", default="groq", help="groq or gemini")
args.add_argument("--customer", help="opaque customer id, e.g. cust_001 (never a name or email)")
args.add_argument("--user", help="opaque user id, e.g. u_42")
args = args.parse_args()

# The trip we want to plan (this becomes the starting shared memory)
model = args.model
trip = {"from_city": "Bengaluru", "to_city": "Delhi", "days": 3, "budget": 35000, "model": model}
print(f"🎯 Goal: {trip['days']}-day trip {trip['from_city']} → {trip['to_city']}, budget ₹{trip['budget']:,}"
      f"  (LLM: {model})")

team = build_graph()
# thread_id (which saved run to pause/resume) + LangSmith metadata and tags (customer, user, env, version)
config = run_config(trip, source="terminal", customer_id=args.customer, user_id=args.user)
last_run_id = None                            # the latest run = its LangSmith trace id: scores and feedback go here


def run(graph_input):
    """STREAM the graph: print each agent's update as soon as that agent finishes.
    Returns the human-approval question if the graph paused, otherwise None."""
    global last_run_id
    run_cfg = new_run(config)                               # each start/resume is its own run in LangSmith
    last_run_id = run_cfg["run_id"]
    print(f"   🔎 Trace ID: {last_run_id}")
    question = None
    try:
        for event in team.stream(graph_input, run_cfg, stream_mode="updates"):
            for node, changes in event.items():             # event = {node_name: what it wrote}
                if node == "__interrupt__":                 # the graph PAUSED for the human
                    question = changes[0].value             # (let the stream finish cleanly, don't return here)
                    continue
                short = str(changes)
                print(f"   📡 Streaming update from {node}: {short[:150]}{'...' if len(short) > 150 else ''}")
    except Exception as error:
        log.exception("trip run failed  trace_id=%s", last_run_id)
        sys.exit(f"\n❌ Sorry, something went wrong ({type(error).__name__}). "
                 f"Please quote Trace ID {last_run_id} when reporting this problem.")
    log.info("trip run finished trace_id=%s paused_for_approval=%s", last_run_id, question is not None)
    return question


def ask_with_timeout(prompt: str, seconds: int):
    """Ask the person a question, but wait at most `seconds`. Returns their reply, or None if no answer."""
    replies = queue.Queue()

    def read_reply():                         # runs in the background, waiting for the keyboard
        try:
            replies.put(input(prompt).strip("﻿ \t"))
        except EOFError:                      # no keyboard (e.g. input piped from a file)
            replies.put(None)

    threading.Thread(target=read_reply, daemon=True).start()
    try:
        return replies.get(timeout=seconds)   # wait here for a reply, up to `seconds`
    except queue.Empty:
        return None


question = run(trip)  # start streaming

# HUMAN IN THE LOOP: while the graph is paused, ask the person and resume with their answer
while question:
    print(f"\n🙋 {question['question']}")
    print(f"   Flights : {question['flight_plan']}")
    print(f"   Hotel   : {question['hotel_plan']}")
    print(f"   Total   : ₹{question['total_cost']:,} of ₹{question['budget']:,}")
    seconds = question["timeout_seconds"]
    reply = ask_with_timeout(f"   Approve? (y/n) [auto-reject in {seconds}s]: ", seconds)

    if reply is None:                                       # nobody answered in time
        print(f"\n   ⏰ No answer within {seconds} seconds.")
        answer = {"approved": False, "timed_out": True}
    else:
        answer = {"approved": reply.lower().startswith("y")}
    question = run(Command(resume=answer))                  # continue streaming from where it paused

# the final shared memory, read from the checkpointer
result = team.get_state(config).values
if result.get("approved"):
    print("\n📋 FINAL PLAN\n")
    print(result["itinerary"])

    # ONLINE EVALUATION: grade this plan automatically; the scores are attached to the run in LangSmith
    print("\n🧪 ONLINE EVALUATION")
    try:
        for r in evaluate_online(last_run_id, result):
            print(f"   {'✅' if r['score'] else '❌'} {r['key']:<16} {r['comment']}")
    except Exception as error:                              # grading must never break the trip
        log.warning("online evaluation failed for trace_id=%s: %s", last_run_id, error)
        print("   (skipped: the evaluator is not available right now)")
else:
    print("\n🛑 Trip rejected. No itinerary was created.")
print(f"🔎 Trace ID: {last_run_id}   (quote this when reporting a problem)")

# USER FEEDBACK: thumbs up / down (+ a comment), saved on the run in LangSmith
reply = ask_with_timeout("\n👍/👎 Was this helpful? (y/n, Enter to skip): ", 30)
if reply and reply.lower()[:1] in ("y", "n"):
    comment = ask_with_timeout("   Any comment? (Enter to skip): ", 60) or None
    send_feedback(last_run_id, "user_feedback", int(reply.lower().startswith("y")), comment)
    print("   Thanks! Your feedback was saved in LangSmith.")
