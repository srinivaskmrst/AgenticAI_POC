"""Talks to the LLM (Groq). Agents use ask_llm() when they need to THINK or DECIDE."""

import json
import os
import time

from dotenv import load_dotenv
from groq import BadRequestError, Groq, RateLimitError

load_dotenv()  # reads GROQ_APIKey and GROQ_MODEL from the .env file
client = Groq(api_key=os.getenv("GROQ_APIKey"))
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def ask_llm(instructions: str, question: str) -> dict:
    """Send instructions + a question to the LLM and get its answer back as a Python dict (JSON)."""
    for attempt in range(5):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                response_format={"type": "json_object"},  # force a JSON answer
                messages=[
                    {"role": "system", "content": instructions + "\nReply only with JSON."},
                    {"role": "user", "content": question},
                ],
            )
            return json.loads(response.choices[0].message.content)
        except RateLimitError:  # free Groq plan: too many requests per minute
            print("      (LLM is busy, waiting 20 seconds...)")
            time.sleep(20)
        except BadRequestError:  # the model sometimes returns broken JSON: just try again
            time.sleep(1)
    raise RuntimeError("The LLM did not answer after 5 tries.")
