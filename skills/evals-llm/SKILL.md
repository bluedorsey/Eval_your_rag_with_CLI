---
name: evals-llm
description: Evaluate a RAG chatbot or question-answering app with the model the user already has - the Claude, Codex or Gemini CLI (no API key), a local Ollama model, or any OpenAI-style API. Measures recall@k, precision@k, MRR, a confusion matrix (should answer vs should refuse), and DeepEval metrics (faithfulness, groundedness, answer relevancy, correctness, hallucination, contextual precision/recall/relevancy). Use when someone asks to test, evaluate, score or benchmark their chatbot, RAG pipeline or retrieval, or asks for its recall and precision.
---

# Evaluate a RAG app

`scripts/evals_llm.py` (in this skill's folder) does the work. You supply two files for the user's project: an adapter and a set of cases.

## Pick the judge

`--judge provider:model`. Use what the user has; ask if it isn't clear, because their questions, documents and answers go to it.

| Judge | Needs |
|---|---|
| `claude:sonnet` (default) | Claude Code, signed in |
| `codex:` or `codex:<model>` | Codex CLI, signed in |
| `gemini:` or `gemini:<model>` | Gemini CLI, signed in |
| `ollama:<model>` | Ollama running; nothing leaves the computer |
| `openai:<model>`, `groq:<model>`, `mistral:<model>`, `openrouter:<model>` | `OPENAI_API_KEY`, `GROQ_API_KEY`, `MISTRAL_API_KEY`, `OPENROUTER_API_KEY` |
| `api:<model>` | any other OpenAI-style API: `EVALS_BASE_URL`, `EVALS_API_KEY` |

Prefer a strong judge, and a different model from the one that answers. Small local models often fail to give valid JSON.
Never write a key into a file; it belongs in the environment.

## 1. Adapter

Find the app's real question-answering path and write `adapter.py` around it. Call the real pipeline; never copy its logic.

```python
def ask(question: str) -> dict:
    ...
    return {"answer": text, "retrieved": [{"id": chunk_id, "text": chunk_text}, ...]}  # best first, exactly what the search returned

CORPUS = [{"id": ..., "text": ...}]  # optional: every chunk. Without it, recall only counts passages the search found.
```

To replace the app's own model, use `complete` where the app calls it. Do this only if the user wants it: the answer scores
then describe the app running on that model, not on its own. Search scores barely change.

```python
from evals_llm import complete
text, usage = complete(system, prompt, model="claude:haiku", tools=None)  # usage["tool_calls"] is set when tools were asked for
```

Use a throwaway workspace or test database if asking writes anything, and delete it afterwards. See `example/adapter.py`.

## 2. Cases

`cases.jsonl`, one per line:

```json
{"id": "a1", "label": "answer", "question": "...", "expected": "the correct answer"}
{"id": "r1", "label": "refuse", "question": "something the documents do not say"}
```

- Use about as many `refuse` cases as `answer` cases, 20 or more of each for a usable result.
- Use the user's golden dataset if there is one. Otherwise write cases from the documents and ask the user to check them.
- Search the documents to confirm that each `refuse` question really has no answer in them.

## 3. Run

```
uv run --with "deepeval>=4.3.7" python <skill>/scripts/evals_llm.py all --adapter adapter.py --cases cases.jsonl --out eval_out --judge claude:sonnet
```

Add `--with` for each package the app needs, or run it in the app's own environment. Steps can be run alone: `ask`, `judge`,
`report`; `check` tests the script itself. Finished work is skipped, so run the same command again after a failure.
`--fresh` asks everything again. `--workers` (default 3) is the number of judge calls at once: lower it
if memory is short or an API answers 429. The exit code is not 0 while anything failed or is not judged. The adapter is called one question at a time. Run long evaluations in the background.

Before judging everything, read a few lines of `answers.jsonl` to confirm the answers and retrieved passages look real.

## 4. Report

Results are in `report.md` and `summary.json`. When telling the user:

- Give errors and unjudged counts with the scores. Never count an error as a pass or a refusal.
- Low precision@k can be normal: compare it with the best possible value in brackets.
- Say which model answered and which one judged. Read the misses yourself: the judge or the expected answer can be wrong.
- Response times through a CLI are slower than a real API.
- Every DeepEval score runs from 0 to 1 and higher is better, hallucination included (1 = none).
- With few cases, say the numbers are rough.
