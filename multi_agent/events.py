"""Tiny event bus: agents announce what they are doing; the UI (or anything else) listens.

Each event is a dict: {"kind": ..., "agent": ..., **details}
Kinds: round, plan, agent_start, tool_call, tool_result, agent_result, draft, review, final, error
"""

_listeners = []


def subscribe(listener) -> None:
    _listeners.append(listener)


def unsubscribe(listener) -> None:
    if listener in _listeners:
        _listeners.remove(listener)


def emit(kind: str, agent: str = "", **details) -> None:
    event = {"kind": kind, "agent": agent, **details}
    for listener in list(_listeners):
        listener(event)
