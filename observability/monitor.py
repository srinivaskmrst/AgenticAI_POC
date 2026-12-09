"""2. PRODUCTION MONITORING  +  5. TOOL MONITORING  +  8. ALERTS

Run:  python -m observability.monitor          (last 24 hours)
      python -m observability.monitor 168      (last 7 days)

Reads statistics from LangSmith (volume, errors, latency, tokens, cost, quality scores, tool usage),
then checks them against THRESHOLDS. If one is crossed, it prints an alert and, if ALERT_WEBHOOK_URL is
set in .env (for example a Slack incoming webhook), posts the alert there too.
Run it on a schedule (Windows Task Scheduler / cron) to get automatic alerts.
"""

import os
import sys
import time
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv
from langsmith import Client
from langsmith.utils import LangSmithRateLimitError

from observability.tracing import PROJECT
from travel_planner.agents import MODELS

load_dotenv()

THRESHOLDS = {                      # alert when a value crosses these
    "error_rate": 0.10,             # more than 10% of trips fail
    "latency_p99": 180,             # the slowest trips take more than 3 minutes
    "total_cost": 1.00,             # more than $1 spent in the period
    "min_quality": 0.80,            # an average quality score (grounded, correct_total, ...) below 80%
    "min_user_feedback": 0.50,      # less than half of users gave thumbs up
    "tool_error_rate": 0.05,        # more than 5% of calls to one tool fail
}
TOOLS = ["search_flights", "search_hotels", "calculate_trip_cost"]

client = Client()


def stats(**filters) -> dict:
    """Ask LangSmith for statistics of the runs that match the filters (waits if LangSmith says 'too many requests')."""
    for attempt in range(5):
        try:
            return client.get_run_stats(project_names=[PROJECT], start_time=since, **filters)
        except LangSmithRateLimitError:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("LangSmith is busy, try again in a minute.")


def check(alerts: list, ok: bool, message: str) -> None:
    if not ok:
        alerts.append(message)


hours = int(sys.argv[1]) if len(sys.argv) > 1 else 24
since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
sys.stdout.reconfigure(encoding="utf-8")
alerts = []

# ---------------------------------------------------------------- 2. production monitoring
trips = stats(is_root=True)
print(f"\n📈 TRAVEL PLANNER: last {hours} hours (LangSmith project '{PROJECT}')")
print(f"   runs            : {trips['run_count']}   (a trip that pauses for approval = 2 runs)")
if not trips["run_count"]:
    sys.exit("   no runs yet: plan a trip first")
print(f"   errors          : {trips['error_rate']:.0%}")
print(f"   latency         : p50 {trips['latency_p50']:.1f} s   p99 {trips['latency_p99']:.1f} s")
print(f"   tokens          : {trips['total_tokens']:,}   (prompt {trips['prompt_tokens']:,}, "
      f"completion {trips['completion_tokens']:,})")
print(f"   cost            : ${trips['total_cost'] or 0:.4f}")
check(alerts, trips["error_rate"] <= THRESHOLDS["error_rate"], f"error rate {trips['error_rate']:.0%}")
check(alerts, trips["latency_p99"] <= THRESHOLDS["latency_p99"], f"p99 latency {trips['latency_p99']:.0f} s")
check(alerts, (trips["total_cost"] or 0) <= THRESHOLDS["total_cost"], f"cost ${trips['total_cost']:.2f}")

print("\n🧠 BY MODEL")
for label, model in MODELS.items():
    s = stats(is_root=True, filter=f'has(tags, "{model}")')   # runs are tagged with their model (tracing.py)
    if s["run_count"]:
        print(f"   {label:<14}: {s['run_count']} runs, errors {s['error_rate']:.0%}, "
              f"p50 {s['latency_p50']:.1f} s, {s['total_tokens']:,} tokens, ${s['total_cost'] or 0:.4f}")

# ---------------------------------------------------------------- quality + user feedback (from 3, 4 and 6)
print("\n🧪 QUALITY SCORES AND USER FEEDBACK (average, 1.0 = best)")
for key, fb in sorted((trips.get("feedback_stats") or {}).items()):
    avg = fb.get("avg")
    if avg is None:
        continue
    print(f"   {key:<16}: {avg:.2f}   ({fb.get('n')} scores)")
    if key == "user_feedback":
        check(alerts, avg >= THRESHOLDS["min_user_feedback"], f"user feedback {avg:.0%} positive")
    else:
        check(alerts, avg >= THRESHOLDS["min_quality"], f"quality '{key}' average {avg:.2f}")

# ---------------------------------------------------------------- 5. tool execution monitoring
print("\n🔧 TOOLS (which tools the LLM chose, how often they failed, how fast they ran)")
for tool in TOOLS:
    s = stats(run_type="tool", filter=f'eq(name, "{tool}")')
    if not s["run_count"]:
        print(f"   {tool:<20}: not called")
        continue
    print(f"   {tool:<20}: {s['run_count']} calls, errors {s['error_rate']:.0%}, p50 {s['latency_p50'] * 1000:.0f} ms")
    check(alerts, s["error_rate"] <= THRESHOLDS["tool_error_rate"], f"tool {tool} error rate {s['error_rate']:.0%}")
print("   (each call's inputs and outputs are in the trace: LangSmith → travel-planner → open a run)")

# ---------------------------------------------------------------- 8. alerts
print()
if not alerts:
    print("✅ All metrics are within thresholds.")
else:
    text = f"🚨 Travel planner alert (last {hours} h): " + "; ".join(alerts)
    print(text)
    webhook = os.getenv("ALERT_WEBHOOK_URL")
    if webhook:
        requests.post(webhook, json={"text": text}, timeout=10)
        print("   → sent to ALERT_WEBHOOK_URL")
