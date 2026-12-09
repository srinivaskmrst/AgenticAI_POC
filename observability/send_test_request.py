"""VERIFY PER-CUSTOMER TRACING

Run:  python -m observability.send_test_request

Plans one trip as the fake customer "cust_test_001" (the plan is rejected automatically at the
approval step, so it's quick), prints the trace ids, then reads the traces back from LangSmith and
checks that they carry the customer metadata and the "customer:cust_test_001" tag.
"""

from dotenv import load_dotenv

load_dotenv()  # load .env before any LangChain / LangSmith import

import asyncio  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import redirect_stdout  # noqa: E402

from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.types import Command  # noqa: E402
from langsmith import Client  # noqa: E402

from observability.tracing import _project_id, new_run, run_config  # noqa: E402
from travel_planner.graph import build_graph  # noqa: E402

CUSTOMER, USER = "cust_test_001", "user_test_001"

sys.stdout.reconfigure(encoding="utf-8")
trip = {"from_city": "Bengaluru", "to_city": "Delhi", "days": 3, "budget": 35000, "model": "groq"}
team = build_graph()
config = run_config(trip, source="test", customer_id=CUSTOMER, user_id=USER)

# 1. the "request": start the trip, then answer the approval question with "reject"
trace_ids = []
for graph_input in (trip, Command(resume={"approved": False})):
    run_cfg = new_run(config)
    trace_ids.append(str(run_cfg["run_id"]))
    with redirect_stdout(io.StringIO()):                    # hide the agents' output
        team.invoke(graph_input, run_cfg)
print(f"Customer {CUSTOMER}: X-Trace-Id = {trace_ids[0]}   (resume after approval: {trace_ids[1]})")

# 2. check in LangSmith that the traces carry the customer
wait_for_all_tracers()
client = Client()
for trace_id in trace_ids:
    for _ in range(10):                                     # LangSmith needs a few seconds to store a run
        try:
            run = asyncio.run(client.runs.retrieve(trace_id, project_id=_project_id(),
                                                   selects=["ID", "METADATA", "TAGS"]))
            break
        except Exception:
            time.sleep(3)
    else:
        sys.exit(f"❌ trace {trace_id} not found in LangSmith")
    metadata = run.metadata or {}
    ok = metadata.get("customer_id") == CUSTOMER and f"customer:{CUSTOMER}" in (run.tags or [])
    print(f"{'✅' if ok else '❌'} {trace_id}: customer_id={metadata.get('customer_id')} "
          f"user_id={metadata.get('user_id')} thread_id={metadata.get('thread_id')} "
          f"app_version={metadata.get('app_version')} environment={metadata.get('environment')}")
    print(f"   tags: {run.tags}")
