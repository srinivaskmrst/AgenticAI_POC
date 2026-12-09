"""1. END-TO-END TRACING  +  6. USER FEEDBACK  +  PER-CUSTOMER TRACES

Tracing is switched on in .env (LANGSMITH_TRACING=true). From then on LangChain/LangGraph record
every graph run, node, agent, LLM call and tool call automatically. Here we only add:
  - our own run_id for each run (= its LangSmith TRACE ID), so we can attach scores and feedback to it,
    and so a customer can quote it when reporting a problem
  - tags and metadata (customer, user, thread, model, app version, environment) so runs can be
    filtered in LangSmith, e.g. all traces of one customer: tag "customer:cust_001"

Every graph call gets its config from run_config() + new_run() below, so no entry point can forget it.
Only opaque internal ids go into metadata and tags: never names, emails or phone numbers.
"""

import logging
import os
import re
import uuid
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()  # load LANGSMITH_* settings before LangChain / LangSmith are imported

import langsmith as ls  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langsmith import Client  # noqa: E402
from langsmith.anonymizer import DEFAULT_SECRET_RULES, create_anonymizer  # noqa: E402

PROJECT = os.getenv("LANGSMITH_PROJECT", "travel-planner")  # set in .env
APP_VERSION = "1.1"                                         # change it when prompts/agents change
ENVIRONMENT = os.getenv("APP_ENV", "dev")                   # dev / staging / prod, set in .env

log = logging.getLogger("travel_planner")

_OPAQUE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # e.g. cust_001: no "@", ".", "+" or spaces

# MASK SENSITIVE DATA: only the matching text is replaced, the rest of the trace stays as it is.
# The LangSmith client runs these rules ON THIS MACHINE on every input, output, error and metadata
# before anything is sent, so the real values never reach LangSmith. (Order matters: longest first.)
PII_RULES = [
    {"pattern": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "replace": "<email>"},
    {"pattern": re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)"), "replace": "<card>"},          # 16 digits
    {"pattern": re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"), "replace": "<aadhaar>"},    # 12 digits
    {"pattern": re.compile(r"(?<![\w+])(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"), "replace": "<phone>"},     # Indian mobile
    {"pattern": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "replace": "<pan>"},
    {"pattern": re.compile(r"\b[A-Z]\d{7}\b"), "replace": "<passport>"},
]
mask_sensitive = create_anonymizer(PII_RULES + DEFAULT_SECRET_RULES)  # + API keys / tokens


def is_enabled() -> bool:
    return bool(os.getenv("LANGSMITH_API_KEY")) and os.getenv("LANGSMITH_TRACING", "").lower() == "true"


# Make every trace (LangChain, LangGraph, agents, LLM and tool calls) use the masking client.
if is_enabled():
    ls.configure(client=Client(anonymizer=mask_sensitive))


def safe_id(value: str | None) -> str:
    """Keep only opaque ids. Anything that looks like personal data (an email, a phone number) or is
    missing becomes "unknown", so it never reaches LangSmith."""
    value = (value or "").strip()
    if not _OPAQUE_ID.match(value) or value.isdigit():  # all digits could be a phone number
        return "unknown"
    return value


def run_config(trip: dict, source: str, customer_id: str | None = None, user_id: str | None = None) -> dict:
    """The config for one trip: the thread to pause/resume, and how its runs appear in LangSmith."""
    customer_id, user_id = safe_id(customer_id), safe_id(user_id)
    thread_id = str(uuid.uuid4())
    metadata = {"customer_id": customer_id, "thread_id": thread_id, "app_version": APP_VERSION,
                "environment": ENVIRONMENT, "model": trip["model"], "source": source,
                "trip": {k: trip[k] for k in ("from_city", "to_city", "days", "budget")}}
    if user_id != "unknown":
        metadata["user_id"] = user_id
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": f"travel-planner ({source}, {trip['model']})",
        "tags": ["travel-planner", source, trip["model"], f"customer:{customer_id}", f"env:{ENVIRONMENT}"],
        "metadata": metadata,
    }


def new_run(config: dict) -> dict:
    """Every graph call (start, and resume after the human answers) is a separate run with its own id.
    We choose the id ourselves, so it is also the run's LangSmith TRACE ID: show it to the customer."""
    run_cfg = {**config, "run_id": uuid.uuid4()}
    log.info("trip run started  customer=%s thread=%s trace_id=%s", config["metadata"]["customer_id"],
             config["configurable"]["thread_id"], run_cfg["run_id"])
    return run_cfg


def send_feedback(run_id, key: str, score: float, comment: str | None = None, source: str = "user") -> None:
    """Attach a score to a run in LangSmith (thumbs up/down from a person, or a score from an evaluator).
    Never breaks the app: if LangSmith is unreachable, it only logs a warning."""
    if not is_enabled() or run_id is None:
        return
    try:
        wait_for_all_tracers()  # make sure the run itself has been sent before we attach feedback to it
        Client().create_feedback(run_id, key=key, score=score, comment=comment, session_id=_project_id(),
                                 feedback_source_type="api" if source == "user" else "model")
    except Exception as error:
        log.warning("could not send feedback %s for trace_id=%s: %s", key, run_id, error)


@lru_cache
def _project_id() -> str:
    """LangSmith needs the project's id (it calls a project a 'session') to store feedback."""
    return str(Client().read_project(project_name=PROJECT).id)
