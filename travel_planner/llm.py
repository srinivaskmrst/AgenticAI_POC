"""The only file that talks to the LLM (Groq).

    ask(system, prompt)               -> text answer
    ask_json(system, prompt, Schema)  -> validated Pydantic object (structured output)

Reads GROQ_APIKey and GROQ_MODEL from .env
"""

import json
import os
import re
import time

from dotenv import load_dotenv
from groq import BadRequestError, Groq, RateLimitError

from travel_planner.events import emit

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
client = Groq(api_key=os.getenv("GROQ_APIKey") or os.getenv("GROQ_API_KEY"), max_retries=2)


def ask(system: str, prompt: str) -> str:
    response = _call(messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    return (response.choices[0].message.content or "").strip()


def ask_json(system: str, prompt: str, schema):
    """Ask for JSON that must match `schema` (a Pydantic model) and return the parsed object."""
    response = _call(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": True, "schema": _strict(schema.model_json_schema())}},
    )
    return schema.model_validate_json(response.choices[0].message.content)


# ------------------------------------------------------------------ plumbing
def _call(**kwargs):
    """Call Groq. Waits out free-tier rate limits and retries the occasional malformed reply."""
    bad_replies = 0
    for _ in range(12):
        try:
            return client.chat.completions.create(model=MODEL, temperature=0.3, **kwargs)
        except RateLimitError as exc:
            if "per day" in str(exc):
                raise
            wait = _retry_after(exc)
            emit("notice", text=f"Groq rate limit reached, waiting {wait:.0f}s...")
            time.sleep(wait)
        except BadRequestError as exc:
            bad_replies += 1
            if bad_replies == 3 or "output_parse_failed" not in str(exc) and "tool_use_failed" not in str(exc):
                raise
            emit("notice", text="Model reply could not be parsed, retrying...")
    raise RuntimeError("Gave up after repeated rate limits.")


def _retry_after(exc: RateLimitError) -> float:
    header = exc.response.headers.get("retry-after") if exc.response is not None else None
    if header:
        return min(float(header) + 0.5, 65)
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
    return min(int(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5, 65) if m else 10.0


def _strict(schema: dict) -> dict:
    """Strict JSON mode needs every object closed and every field required."""
    schema = json.loads(json.dumps(schema))

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    return schema
