# Eval your RAG with a CLI

Test a RAG chatbot with the model you already have. Sign in to the Claude, Codex or Gemini CLI and you need no API key; a
local Ollama model or any OpenAI-style API works too.

## What you get

- Confusion matrix (should answer / should refuse) with precision, recall, F1 and accuracy
- Search precision@k, recall@k and MRR
- DeepEval: answer relevancy, faithfulness, groundedness, correctness, hallucination, contextual precision, recall and relevancy

## Models

| `--judge` | Needs | Tested |
|---|---|---|
| `claude:sonnet` (default) | Claude Code, signed in | yes |
| `codex:` or `codex:<model>` | Codex CLI, signed in | yes |
| `groq:<model>` | `GROQ_API_KEY` | yes |
| `gemini:` or `gemini:<model>` | Gemini CLI, signed in | not yet |
| `ollama:<model>` | Ollama running | not yet |
| `openai:<model>`, `mistral:<model>`, `openrouter:<model>` | `OPENAI_API_KEY`, `MISTRAL_API_KEY`, `OPENROUTER_API_KEY` | not yet |
| `api:<model>` | `EVALS_BASE_URL`, `EVALS_API_KEY` | not yet |

Everything except the three CLIs goes through the same code as Groq.

## Install

You need [uv](https://docs.astral.sh/uv/).

**Claude Code:**

    /plugin marketplace add bluedorsey/Eval_your_rag_with_CLI
    /plugin install evals-llm-skill@evals-llm

**Codex or another agent that reads `SKILL.md` files:** copy `skills/evals-llm` into its skills folder (Codex: `~/.codex/skills`).

Then ask: "Evaluate my chatbot's recall and precision". The skill explains how to connect your app and write the questions.

## Without an agent

    git clone https://github.com/bluedorsey/Eval_your_rag_with_CLI.git
    cd Eval_your_rag_with_CLI/skills/evals-llm
    uv run --with "deepeval>=4.3.7" python scripts/evals_llm.py all --adapter example/adapter.py --cases example/cases.jsonl --out ./eval_out --judge codex:

The example is a small made-up shop. `EVALS_APP_MODEL` picks the model that answers in it (default `claude:haiku`).

To test your own app, write an `adapter.py` with `ask(question)` and a `cases.jsonl`; see [SKILL.md](skills/evals-llm/SKILL.md).

## Privacy

Your questions, documents and answers are sent to the model you choose. With `ollama:` they stay on your computer. Runs count
against your plan or API usage.
