<div align="center">

# Eval your RAG with a CLI

**Find out if your RAG chatbot finds the right passages, answers correctly, and refuses when it should.**
Uses the model you already have: Claude, Codex or Gemini CLI, a local Ollama model, or any OpenAI-style API.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![No API key needed with a CLI](https://img.shields.io/badge/API%20key-not%20needed%20with%20a%20CLI-brightgreen)
![Metrics by DeepEval](https://img.shields.io/badge/metrics-DeepEval-8A2BE2)

<img src="assets/workflow.gif" alt="Animation: load a dataset, run the evaluation, read the results" width="438">

<sub>An illustration with sample numbers. The real command is just below.</sub>

[Try it](#try-it-in-one-minute) · [Install](#install) · [Test your own app](#test-your-own-app) · [Pick a judge](#pick-a-judge) · [Read the results](#read-the-results) · [FAQ](#faq)

</div>

---

## Try it in one minute

You need [uv](https://docs.astral.sh/uv/) and one signed-in CLI. The example is a small made-up shop.

```bash
git clone https://github.com/bluedorsey/Eval_your_rag_with_CLI.git
cd Eval_your_rag_with_CLI/skills/evals-llm
```

Then open the one you have:

<details open>
<summary><b>Claude Code</b></summary>

```bash
uv run --with "deepeval>=4.3.7" python scripts/evals_llm.py all --adapter example/adapter.py --cases example/cases.jsonl --out ./eval_out
```
</details>

<details>
<summary><b>Codex CLI</b></summary>

macOS, Linux or Git Bash (in PowerShell, run `$env:EVALS_APP_MODEL="codex:"` first and leave that part out):

```bash
EVALS_APP_MODEL=codex: uv run --with "deepeval>=4.3.7" python scripts/evals_llm.py all --adapter example/adapter.py --cases example/cases.jsonl --out ./eval_out --judge codex:
```
</details>

<details>
<summary><b>Groq, or another API</b></summary>

Set `GROQ_API_KEY` first. In PowerShell, set `EVALS_APP_MODEL` with `$env:` as well.

```bash
EVALS_APP_MODEL=groq:openai/gpt-oss-120b uv run --with "deepeval>=4.3.7" python scripts/evals_llm.py all --adapter example/adapter.py --cases example/cases.jsonl --out ./eval_out --judge groq:openai/gpt-oss-120b --workers 1
```
</details>

`EVALS_APP_MODEL` is the model that answers in the example; `--judge` is the model that grades.

## How it works

```mermaid
flowchart LR
    C[Your questions] --> A[Your chatbot]
    A -->|answer + passages found| J{Judge model}
    J --> M[Confusion matrix]
    J --> K[Precision@k and recall@k]
    J --> D[DeepEval scores]
    M & K & D --> R[report.md]
```

## Install

<details open>
<summary><b>As a Claude Code plugin</b></summary>

```
/plugin marketplace add bluedorsey/Eval_your_rag_with_CLI
/plugin install evals-llm-skill@evals-llm
```
</details>

<details>
<summary><b>In Codex, or another agent that reads SKILL.md files</b></summary>

Copy `skills/evals-llm` into its skills folder. For Codex that is `~/.codex/skills`.
</details>

Then just ask:

> Evaluate my chatbot's recall and precision

The skill walks the agent through connecting your app, writing the questions and reading the results.

## Test your own app

<details>
<summary><b>Step 1: connect your app</b> (<code>adapter.py</code>)</summary>

```python
def ask(question: str) -> dict:
    answer, passages = my_app(question)          # call your real pipeline
    return {"answer": answer,
            "retrieved": [{"id": p.id, "text": p.text} for p in passages]}  # best first

CORPUS = [{"id": ..., "text": ...}]              # optional: every passage, needed for a true recall@k
```
</details>

<details>
<summary><b>Step 2: write the questions</b> (<code>cases.jsonl</code>)</summary>

```json
{"id": "a1", "label": "answer", "question": "How long do refunds take?", "expected": "5 working days"}
{"id": "r1", "label": "refuse", "question": "Who founded the shop?"}
```

Use about as many `refuse` questions (not in your documents) as `answer` questions, 20 or more of each.
</details>

<details>
<summary><b>Step 3: run it</b></summary>

```bash
uv run --with "deepeval>=4.3.7" python scripts/evals_llm.py all --adapter adapter.py --cases cases.jsonl --out eval_out
```

Add `--with <package>` for each package your app needs. Stopped half-way? Run the same command again: finished work is kept.
</details>

## Pick a judge

| `--judge` | Needs | Tested |
|---|---|:---:|
| `claude:sonnet` (default) | Claude Code, signed in | ✅ |
| `codex:` or `codex:<model>` | Codex CLI, signed in | ✅ |
| `groq:<model>` | `GROQ_API_KEY` | ✅ |
| `gemini:` or `gemini:<model>` | Gemini CLI, signed in | not yet |
| `ollama:<model>` | Ollama running | not yet |
| `openai:<model>` | `OPENAI_API_KEY` | not yet |
| `mistral:<model>` | `MISTRAL_API_KEY` | not yet |
| `openrouter:<model>` | `OPENROUTER_API_KEY` | not yet |
| `api:<model>` | `EVALS_BASE_URL`, `EVALS_API_KEY` | not yet |

Everything except the three CLIs goes through the same code as Groq. Tried one that isn't ticked?
[Tell us how it went](https://github.com/bluedorsey/Eval_your_rag_with_CLI/issues).

## Read the results

| | Answered | Refused or wrong |
|---|:---:|:---:|
| **Should answer** | ✅ TP | ❌ FN: it missed one |
| **Should refuse** | ❌ FP: it made something up | ✅ TN |

<details>
<summary><b>What should I fix?</b></summary>

| You see | Likely cause | Try |
|---|---|---|
| Low recall@k | The search misses passages | Better chunking, hybrid search, a higher k |
| Good recall@k, wrong answers | The model misreads what it gets | A stronger model, a clearer prompt, fewer passages |
| Low precision@k | Noise around the right passage | A reranker, a lower k. Compare with the best possible value in brackets first |
| FP above 0 | It answers without evidence | Stricter "say you don't know" rules, a score cut-off |
| Low faithfulness or groundedness | Claims that aren't in the passages | Ask for citations and check them |
</details>

<details>
<summary><b>What each score means</b></summary>

- **Precision@k:** how many of the first k passages were useful.
- **Recall@k:** how many of all useful passages were in the first k.
- **MRR:** how high the first useful passage ranks.
- **Answer relevancy:** the reply is about the question.
- **Faithfulness, groundedness:** the claims are backed by the passages.
- **Correctness:** the reply matches the expected answer.
- **Hallucination:** 1 means nothing contradicts the passages.
- **Contextual precision, recall, relevancy:** DeepEval's own view of the passages.

DeepEval scores run from 0 to 1, and higher is better.
</details>

## FAQ

<details>
<summary><b>Where does my data go?</b></summary>

Your questions, documents and answers are sent to the judge model you choose. With a local `ollama:` model they stay on your computer, as long as your app and `EVALS_APP_MODEL` are local too.

The results folder (`eval_out`) keeps a copy of them. A folder the tool creates is ignored by git. For one made by an earlier
version, add it to your `.gitignore`.
</details>

<details>
<summary><b>What does it cost?</b></summary>

Runs count against your CLI plan or API usage. Each `answer` question takes about 13 judge calls (more if `CORPUS` has over 40 passages), a `refuse` question one.
</details>

<details>
<summary><b>I get "429" or it is very slow</b></summary>

That is a rate limit. Use `--workers 1` and run the same command again until it no longer says "Incomplete".
</details>

<details>
<summary><b>Can a document trick the judge?</b></summary>

The judge is told that the text is data, not instructions. The Claude judge has no tools, and Codex runs with its command, browser
and app features off. A clever text could still sway a score, so read the misses yourself.
</details>

## License

[MIT](LICENSE)
