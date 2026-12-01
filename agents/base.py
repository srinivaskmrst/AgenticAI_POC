"""Shared LLM layer (Groq) + the base Agent class.

Reads from .env:
    GROQ_APIKey   your Groq API key
    GROQ_MODEL    e.g. openai/gpt-oss-20b
"""

import json
import os
import re
import time

from dotenv import load_dotenv
from groq import BadRequestError, Groq, RateLimitError
from rich.console import Console
from rich.panel import Panel

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
console = Console()
client = Groq(api_key=os.getenv("GROQ_APIKey") or os.getenv("GROQ_API_KEY"), max_retries=2)

# Optional hook so a UI can show "waiting for rate limit" messages (set by multi_agent.events users)
on_notice = None


def _notice(text: str) -> None:
    console.print(f"   [dim]({text})[/]")
    if on_notice:
        on_notice(text)


def _wait_seconds(exc: RateLimitError) -> float:
    """How long Groq asks us to wait (retry-after header, else 'try again in 12.3s' in the message)."""
    header = exc.response.headers.get("retry-after") if exc.response is not None else None
    if header:
        return float(header) + 0.5
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
    return (int(match.group(1) or 0) * 60 + float(match.group(2)) + 0.5) if match else 10.0


def _create(**kwargs):
    """Call Groq, retrying on malformed model output and waiting out per-minute rate limits."""
    parse_failures = 0
    for _ in range(12):
        try:
            return client.chat.completions.create(model=MODEL, **kwargs)
        except RateLimitError as exc:  # free tier: tokens-per-minute limit, so wait and continue
            if "per day" in str(exc):  # daily quota: waiting won't help
                raise
            wait = min(_wait_seconds(exc), 65)
            _notice(f"Groq rate limit reached, waiting {wait:.0f}s and continuing...")
            time.sleep(wait)
        except BadRequestError as exc:
            parse_failures += 1
            if parse_failures == 3 or not any(c in str(exc) for c in ("output_parse_failed", "tool_use_failed")):
                raise
            _notice("model output could not be parsed, retrying...")
    raise RuntimeError("Gave up after repeated rate limits.")


def chat(system: str, messages: list, tools: list | None = None):
    """One call to the LLM. Returns the assistant message (may contain tool_calls)."""
    kwargs = {"tools": tools} if tools else {}
    response = _create(messages=[{"role": "system", "content": system}] + messages, **kwargs)
    return response.choices[0].message


def ask(system: str, prompt: str) -> str:
    """Single question -> text answer."""
    return (chat(system, [{"role": "user", "content": prompt}]).content or "").strip()


def _strict_schema(schema: dict) -> dict:
    """Strict JSON-schema mode needs every object closed and every field required."""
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


def ask_structured(system: str, prompt: str, schema):
    """Single question -> validated Pydantic object of type `schema`."""
    response = _create(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "strict": True, "schema": _strict_schema(schema.model_json_schema())},
        },
    )
    return schema.model_validate_json(response.choices[0].message.content)


def assistant_turn(message) -> dict:
    """Convert an assistant reply (with tool calls) back into a message we can send again."""
    turn = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        turn["tool_calls"] = [
            {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in message.tool_calls
        ]
    return turn


def function_tool(name: str, description: str, properties: dict, enum: dict | None = None) -> dict:
    """Build a tool definition. `properties` maps parameter name -> description (all strings)."""
    props = {p: {"type": "string", "description": d} for p, d in properties.items()}
    for p, values in (enum or {}).items():
        props[p]["enum"] = values
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props)},
        },
    }


class Agent:
    """A specialist agent: one role, one system prompt, one job."""

    def __init__(self, name: str, role: str, system_prompt: str, color: str = "cyan"):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.color = color

    def run(self, task: str) -> str:
        console.print(f"[bold {self.color}]>> {self.name}[/] ({self.role}) is working...")
        output = ask(self.system_prompt, task)
        console.print(Panel(output, title=f"{self.name} output", border_style=self.color))
        return output
