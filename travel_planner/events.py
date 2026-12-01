"""Event bus: agents announce what they do; the terminal (main.py) or the web UI (app.py) displays it.

This keeps the agents free of any printing / UI code.
Each event is a dict like {"kind": "tool", "agent": "Flight agent", ...}.
"""

_listeners = []


def subscribe(listener) -> None:
    _listeners.append(listener)


def unsubscribe(listener) -> None:
    if listener in _listeners:
        _listeners.remove(listener)


def emit(kind: str, agent: str = "", **details) -> None:
    for listener in list(_listeners):
        listener({"kind": kind, "agent": agent, **details})
