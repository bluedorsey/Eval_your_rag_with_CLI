"""A tiny made-up shop: word-overlap search, and any model as its model (EVALS_APP_MODEL). Replace ask() with a call to your own app."""
import os
import re

from evals_llm import complete

CORPUS = [
    {"id": "returns", "text": "Returns: items can be sent back within 30 days of delivery. Refunds take 5 working days."},
    {"id": "shipping", "text": "Shipping: orders over 50 euros ship free. Smaller orders cost 4 euros to ship."},
    {"id": "hours", "text": "The shop in Lyon is open Tuesday to Saturday, 10:00 to 18:00."},
    {"id": "lamp", "text": "The Orion lamp costs 79 euros, is 40 cm tall and comes in black or brass."},
]


def words(text: str) -> set[str]:
    return set(re.findall(r"\w{4,}", text.lower()))


def ask(question: str) -> dict:
    ranked = sorted(CORPUS, key=lambda c: -len(words(question) & words(c["text"])))[:2]
    sources = "\n".join(c["text"] for c in ranked)
    answer, _ = complete("Answer in one or two sentences, only from the sources. If they don't hold the answer, say you don't know.",
                         f"Sources:\n{sources}\n\nQuestion: {question}",
                         os.environ.get("EVALS_APP_MODEL", "claude:haiku"))
    return {"answer": answer, "retrieved": ranked}
