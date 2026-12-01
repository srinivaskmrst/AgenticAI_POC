"""The team of specialist agents the orchestrator can delegate to."""

from agents.base import Agent

researcher = Agent(
    name="Researcher",
    role="gathers facts",
    color="green",
    system_prompt=(
        "You are a research specialist. Given a topic, produce 5-7 concise, accurate "
        "bullet-point facts and key insights. No introduction, just the bullets."
    ),
)

writer = Agent(
    name="Writer",
    role="drafts content",
    color="magenta",
    system_prompt=(
        "You are a professional writer. Turn the research notes (and any reviewer feedback) "
        "you are given into a clear, engaging article of about 200 words with a title."
    ),
)

reviewer = Agent(
    name="Reviewer",
    role="checks quality",
    color="yellow",
    system_prompt=(
        "You are a strict editor. Review the draft for accuracy, clarity and structure. "
        "Start your reply with exactly 'APPROVED' if it is ready to publish, otherwise "
        "start with 'REVISE' followed by 2-4 specific, actionable improvements."
    ),
)

TEAM = {a.name.lower(): a for a in (researcher, writer, reviewer)}
