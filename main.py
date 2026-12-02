"""Start here:  python main.py"""

import sys

from travel_planner.graph import build_graph

sys.stdout.reconfigure(encoding="utf-8")  # so ₹ and emoji print correctly on Windows

# The trip we want to plan (this becomes the starting shared memory)
trip = {"from_city": "Bengaluru", "to_city": "Delhi", "days": 3, "budget": 35000}
print(f"🎯 Goal: {trip['days']}-day trip {trip['from_city']} → {trip['to_city']}, budget ₹{trip['budget']:,}")

team = build_graph()
result = team.invoke(trip)  # runs the agents; returns the final shared memory

print("\n📋 FINAL PLAN\n")
print(result["itinerary"])
