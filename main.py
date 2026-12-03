"""Start here:  python main.py"""

import queue
import sys
import threading

from langgraph.types import Command

from travel_planner.graph import build_graph

sys.stdout.reconfigure(encoding="utf-8")  # so ₹ and emoji print correctly on Windows

# The trip we want to plan (this becomes the starting shared memory)
trip = {"from_city": "Bengaluru", "to_city": "Delhi", "days": 3, "budget": 35000}
print(f"🎯 Goal: {trip['days']}-day trip {trip['from_city']} → {trip['to_city']}, budget ₹{trip['budget']:,}")

team = build_graph()
config = {"configurable": {"thread_id": "trip-1"}}  # thread_id = which saved run to pause/resume


def run(graph_input):
    """STREAM the graph: print each agent's update as soon as that agent finishes.
    Returns the human-approval question if the graph paused, otherwise None."""
    for event in team.stream(graph_input, config, stream_mode="updates"):
        for node, changes in event.items():                 # event = {node_name: what it wrote}
            if node == "__interrupt__":                     # the graph PAUSED for the human
                return changes[0].value
            short = str(changes)
            print(f"   📡 Streaming update from {node}: {short[:150]}{'...' if len(short) > 150 else ''}")
    return None


def ask_with_timeout(prompt: str, seconds: int):
    """Ask the person a question, but wait at most `seconds`. Returns their reply, or None if time ran out."""
    replies = queue.Queue()

    def read_reply():                         # runs in the background, waiting for the keyboard
        try:
            replies.put(input(prompt))
        except EOFError:                      # no keyboard (e.g. input piped from a file)
            pass

    threading.Thread(target=read_reply, daemon=True).start()
    try:
        return replies.get(timeout=seconds)   # wait here for a reply, up to `seconds`
    except queue.Empty:
        return None


question = run(trip)  # start streaming

# HUMAN IN THE LOOP: while the graph is paused, ask the person and resume with their answer
while question:
    print(f"\n🙋 {question['question']}")
    print(f"   Flights : {question['flights']['outbound']} + {question['flights']['return']}")
    print(f"   Hotel   : {question['hotel']['name']} (₹{question['hotel']['price_per_night']:,}/night)")
    print(f"   Total   : ₹{question['total_cost']:,} of ₹{question['budget']:,}")
    seconds = question["timeout_seconds"]
    reply = ask_with_timeout(f"   Approve? (y/n) [auto-reject in {seconds}s]: ", seconds)

    if reply is None:                                       # nobody answered in time
        print(f"\n   ⏰ No answer within {seconds} seconds.")
        answer = {"approved": False, "timed_out": True}
    else:
        answer = {"approved": reply.strip("﻿ \t").lower().startswith("y")}
    question = run(Command(resume=answer))                  # continue streaming from where it paused

# the final shared memory, read from the checkpointer
result = team.get_state(config).values
if result.get("approved"):
    print("\n📋 FINAL PLAN\n")
    print(result["itinerary"])
else:
    print("\n🛑 Trip rejected. No itinerary was created.")
