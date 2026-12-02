"""The LLM (Groq, through LangChain). Agents use it to THINK and DECIDE."""

import json
import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()  # reads GROQ_APIKey and GROQ_MODEL from .env
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), api_key=os.getenv("GROQ_APIKey"),
               max_retries=5)  # waits and retries if Groq's free plan is busy


def ask_llm(instructions: str, question: str) -> str:
    """Ask the LLM; get a text answer."""
    reply = llm.invoke([SystemMessage(instructions), HumanMessage(question)])
    return reply.content


def ask_llm_json(instructions: str, question: str) -> dict:
    """Ask the LLM; get a JSON answer back as a Python dict."""
    json_llm = llm.bind(response_format={"type": "json_object"})
    for _ in range(3):  # small models sometimes return broken JSON: try again
        try:
            reply = json_llm.invoke([SystemMessage(instructions + " Reply only with JSON."), HumanMessage(question)])
            return json.loads(reply.content)
        except Exception:
            pass
    raise RuntimeError("The LLM did not return valid JSON.")
