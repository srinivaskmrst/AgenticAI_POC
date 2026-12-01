"""Start here. Run:  python main.py
           or:  python main.py "Plan my 2-day Delhi trip under ₹25,000"
"""

import sys

from travel_planner.graph import build_graph

sys.stdout.reconfigure(encoding="utf-8")  # so ₹ and emoji print correctly on Windows

goal = " ".join(sys.argv[1:]) or "Plan my 3-day Delhi business trip under ₹35,000."
print(f"🎯 Goal: {goal}\n")

team = build_graph()
result = team.invoke({"goal": goal})  # runs all the agents; returns the final shared memory

print("\n📋 FINAL PLAN")
print(f"   Flights : {result['flight']['outbound']} (to {result['trip']['to']}) + {result['flight']['return']} (back)")
print(f"   Hotel   : {result['hotel']['name']} ({result['trip']['days'] - 1} nights)")
print(f"   Total   : ₹{result['total_cost']:,} of ₹{result['trip']['budget']:,} budget")
