"""Run this LangChain + LangGraph example on its own (it is separate from the project's main.py):

    python langchain\\run.py
    python langchain\\run.py "Plan my 2-day Delhi trip under ₹25,000"
"""

import sys

from graph import build_graph

sys.stdout.reconfigure(encoding="utf-8")  # so ₹ and emoji print correctly on Windows

request = " ".join(sys.argv[1:]) or "Plan my 3-day Delhi business trip under ₹35,000."
print(f"🎯 {request}")

result = build_graph().invoke({"request": request})

print("\n📋 FINAL PLAN\n")
print(result["final_plan"])
