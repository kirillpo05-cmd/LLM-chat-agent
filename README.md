<div align="center">

# 🧠 LLM Agent Assisted Chat Messenger

**A chat messenger with an embedded LLM agent that helps the reader understand every incoming message in real time.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Llama](https://img.shields.io/badge/LLM-Llama%203.3%2070B-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Thesis](https://img.shields.io/badge/Bachelor%20Thesis-RTU%202026-red)

<br>

<img src="docs/screenshot.png" alt="Chat UI: the agent explains 'microservices architecture' and 'circuit breaker pattern' and flags a question" width="460">

<sub>The chat UI with agent annotations. The annotation texts are real Llama 3.3 70B outputs from the evaluation run (<code>llm_results.json</code>).</sub>

</div>

---

## TL;DR

For every incoming message, an LLM agent decides in real time whether the message contains a **question** (and answers it) or **complex content** — jargon, acronyms, domain terms — (and explains it in plain language), using the recent conversation as context and never explaining the same term twice. It returns a **strictly validated JSON result** that drives the UI, is served with **multi-provider fallbacks** for reliability, and was **rigorously evaluated against a classical ML baseline** — reaching **F1 0.98–0.99 vs 0.87–0.92**.

> 🎓 Developed as a Bachelor thesis project at **Riga Technical University (2026)** — designed, built and evaluated solo.

---

## ✨ What it does

When a new message arrives, the agent analyzes it and produces a short, helpful annotation for the reader:

- **❓ Question detection & answering** — recognizes direct and indirect questions and generates a concise answer (1–3 sentences), using prior messages when the answer is already in the conversation.
- **📖 Complex-content detection & explanation** — flags technical terms, acronyms, and specialized vocabulary a non-specialist might not know, and explains them simply.
- **🧵 Context awareness** — keeps a bounded window of recent messages so answers take the conversation into account.
- **🔁 No repeated explanations** — tracks already-explained terms and skips them.
- **🌍 Multilingual** — replies in the same language as the incoming message.

The agent returns a structured JSON result (`has_question`, `question_answer`, `has_complex_content`, `complex_content_answer`, `explained_terms`), which is then rendered into the annotation shown to the user.

---

## 🏗️ How it works

```
Incoming message
      │
      ▼
Preprocessing        normalize repeated chars/punctuation → tokenize (NLTK) → filter
      │
      ▼
Context window       bounded history (last N messages) + current message appended last
      │
      ▼
LLM processor        structured system prompt → Llama 3.3 70B → validated JSON result
      │
      ▼
Annotation renderer  builds the final answer/explanation string
      │
      ▼
Annotation shown to the recipient (Flask web UI)
```

The pipeline is deliberately modular: each stage (preprocessing, context, LLM call, rendering) is an isolated, independently testable component.

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Web** | Flask (REST endpoints + HTML/JS chat UI) |
| **LLM** | Llama 3.3 70B via **OpenRouter**, **Groq** and **Fireworks AI** — tried in that order, with automatic fallback to the next provider |
| **NLP preprocessing** | NLTK |
| **ML baseline & evaluation** | scikit-learn (TF-IDF + LinearSVC), sentence-transformers (semantic answer scoring) |

---

## 📊 Evaluation

A core part of the thesis is measuring whether an LLM actually outperforms a classical machine-learning baseline on this task — **measured, not assumed**.

**Method**
- A hand-labeled dataset of **200 messages** (`dataset_200_with answers.json`), each annotated with `has_question`, `has_complex_content`, and an `expected_answer`.
- **Baseline:** TF-IDF features + Linear SVM, one classifier per label.
- **LLM:** Llama 3.3 70B with the structured prompt.
- **Metrics:** precision, recall and F1 for both detection tasks; answer quality as cosine similarity between the generated and expected answer using sentence-transformer embeddings.

**Results**

| Task | Metric | Baseline (TF-IDF + SVM) | LLM (Llama 3.3 70B) |
|------|--------|:-----------------------:|:-------------------:|
| Question detection | F1 | 0.87 | **0.98** |
| Complex-content detection | F1 | 0.92 | **0.99** |
| Answer quality | Avg. cosine similarity | — | **0.85** |

The LLM outperforms the baseline on both detection tasks while also producing high-quality natural-language answers and explanations.

Reproduce the results:

```bash
python evaluate_llm.py        # generates llm_results.json
python evaluate_baseline.py   # trains baseline, computes metrics -> validation_results.json
```

The saved results above come from Llama 3.3 70B with the original prompt. The local model takes about 11 s per message, so a full run takes over half an hour; `python evaluate_llm.py --limit 10 --output llm_results_quick.json` checks 10 messages per label group instead.

### Small-talk router

Can a cheap filter skip the LLM for messages that obviously need no annotation? `python evaluate_router.py` measures this offline:

| Router | LLM calls saved (multilingual set) | Needed messages wrongly skipped |
|---|:---:|:---:|
| Small-talk word list (used by the app) | 33% of 42% possible | 0 |
| TF-IDF + SVM baseline, threshold 0 | 81% | 15 |
| TF-IDF + SVM baseline, threshold −0.25 | 3% | 1 |

The SVM, trained on English messages, scores Russian and Latvian questions like "ok", so it cannot be used as a router. The multilingual set (`dataset_multilingual.json`, 36 messages) was labeled by hand for this project.

### Comparing models

`python benchmark_models.py --models ollama:qwen3.5:4b ollama:llama3.2:3b` compares models on the same English and multilingual messages: F1, failed answers, latency and cost per 1000 messages. Cloud models only run with `--allow-paid`.

Results on this laptop (GTX 1650 4 GB), 76 messages: 40 English, 36 English/Russian/Latvian with history:

| Model | F1 question | F1 complex | Median / p90 latency | $ per 1000 messages |
|---|:---:|:---:|:---:|:---:|
| qwen3.5:4b (default) | 0.99 | 0.97 | 11.0 s / 14.7 s | 0 |
| llama3.2:3b | 0.99 | 0.90 | 6.4 s / 10.0 s | 0 |
| llama3.1:8b | 0.96 | 0.98 | 18.2 s / 29.5 s | 0 |
| gemini-3.1-flash-lite (Gemini API free tier) | 0.96 | 1.00 | 1.9 s / 7.1 s | 0 (free tier, about 500 requests a day) |

F1 only checks *whether* a note is needed, not whether it is right. Read side by side, llama3.2:3b often gets the facts wrong ("idempotency is a financial instrument"), and llama3.1:8b misses on Latvian ("cloud computing is a way of making clouds"). qwen3.5:4b gave the fewest wrong explanations, which is why it is the default. gemini-3.1-flash-lite, through the Gemini API's free tier, is about six times faster and its explanations read best of all, but two of its 76 calls timed out and the free tier sends messages to Google, which may use them to improve its products; `LLM_PROVIDERS=gemini,ollama` uses it with the local model as a fallback.

### Judging the notes themselves

F1 only checks whether the model decided to write a note. `judge_answers.py` asks a judge model whether each note is right: true facts, answers the actual question, same language as the message, plain and short. It reads the results of `benchmark_models.py` or `eval_prompt.py --report`:

```bash
python judge_answers.py benchmark_results.json --model ollama:qwen3.5:4b
```

The default judge is the local model, which is free but weak and tends to approve its own notes. A stronger cloud judge only runs with `--allow-paid`. Before trusting any judge, mark the sampled notes in the output by hand (`"human_ok": true/false`) and run `--agreement` to see how often you and the judge agree. `evaluate_baseline.py` still reports cosine similarity, which cannot tell a wrong definition from a right one.

### Prompt regression in CI

The system prompt lives in its own file, `prompts/system_prompt.md`. On every pull request, GitHub Actions (`.github/workflows/prompt-regression.yml`) runs the local model on a fixed set of 39 messages in English, Russian and Latvian (`eval/ci_set.json`). The check fails if F1 drops below the baseline in `eval/ci_baseline.json` by more than its tolerance (0.02, less than one wrong decision). It runs on the CPU of the GitHub runner: no API keys and no cost, about 45 minutes. Pull requests that do not touch the prompt or the analysis code skip it in seconds.

Run the same check locally with `python eval_prompt.py`. After an intentional change, `python eval_prompt.py --update-baseline` saves the new scores; the changed baseline then shows up in the pull request for review. The GitHub runner's CPU can answer slightly differently from a local GPU; if the first CI run fails without a real change, run the workflow by hand with "update baseline" checked and copy the printed baseline into `eval/ci_baseline.json`.

To make a failed check block merging, mark "Prompt regression" as a required status check in the repository's branch protection rule for `main`.

### Labeling a larger dataset

`annotation/` holds a draft of 610 messages in English, Russian and Latvian, without labels, and the tools to label them with two people:

1. `python annotation/build.py` builds `annotation/annotate.html`, a single page that works offline. Each annotator opens it, labels every message (about 1.5–2 hours) following `annotation/GUIDELINES.md`, and downloads a labels file.
2. `python annotation/agreement.py labels_a.json labels_b.json` prints Cohen's kappa per label and language, and writes the disagreements to `annotation/disagreements.json`.
3. After the annotators decide the disagreements together, `--resolved annotation/disagreements.json --gold dataset_gold.json` writes the final dataset.

The draft messages were written for this project; the Russian and Latvian sets largely mirror the English one, so differences between languages are easier to compare.

`dataset_large.json` is this set labeled by one annotator, Claude, following the guidelines (`annotation/labels_claude.json`; 36 messages marked unsure, with a reason). It has not been checked by a second annotator yet, so there is no agreement score for it. When a person labels the same messages, `python annotation/agreement.py annotation/labels_claude.json labels_<name>.json` gives the agreement.

---

## 🚀 Getting started

**Prerequisites:** Python 3.10+ and either [Ollama](https://ollama.com) with a local model (free, default) or an API key for OpenRouter, Groq or Fireworks AI.

Local model, no API costs:

```bash
ollama pull qwen3.5:4b
```

```bash
git clone https://github.com/kirillpo05-cmd/LLM-chat-agent.git
cd LLM-chat-agent

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
# for tests and evaluation scripts: pip install -r requirements-dev.txt
```

Optionally create a `.env` file in the project root (see `.env.example`). Providers are tried in the order of `LLM_PROVIDERS`; the default is `ollama` only, so nothing is paid for. To use the cloud model, set for example `LLM_PROVIDERS=openrouter` or `LLM_PROVIDERS=ollama,openrouter`:

```
OLLAMA_MODEL=qwen3.5:4b
LLM_PROVIDERS=ollama
OLLAMA_KEEP_ALIVE=10m               # how long the model stays in memory (Ollama default: 5m)
ROUTER_ENABLED=1                    # skip the LLM for small talk ("ok", "спасибо")
RESULT_CACHE_ENABLED=1              # reuse answers to "What is X?" across conversations
FLASK_DEBUG=0                       # 1 turns on Flask debug mode; keep it off
LLM_ASSISTED_CHAT_MESSENGER=your_openrouter_key_here
GROQ_API_KEY=your_api_key_here
FIREWORKS_API_KEY=your_api_key_here
```

NLTK tokenizer data (`punkt`, `punkt_tab`) downloads automatically on first run.

```bash
python app.py
```

Open `http://localhost:5000` and start chatting. The header shows the model state; the model starts loading as soon as the page opens. You can keep typing while earlier messages are analyzed, and each annotation appears under its own message as the model writes it. Every browser tab is a separate conversation.

Two shortcuts avoid the model entirely: small talk such as "ok" or "спасибо" gets no annotation (`router.py`), and a repeated "What is X?" is answered from a cache shared by all conversations (`result_cache.py`).

The server only accepts connections from this computer (`127.0.0.1`).

Run the tests (no model or network needed):

```bash
python -m pytest
```

---

## 📁 Project structure

```
.
├── app.py                          Flask app: / (UI), /send, /reset, /status, /warmup; one session per tab
├── preprocessing.py                MessagePreprocessor: normalization, tokenization, filtering
├── context_window.py               ContextWindowBuilder: bounded recent-message history
├── llm_processor.py                LLMProcessor: system prompt, LLM call + JSON validation
├── annotation_renderer.py          Renders the final annotation string
├── router.py                       Small-talk filter that skips the LLM
├── result_cache.py                 Cache for history-independent answers ("What is X?")
├── baseline.py                     TF-IDF + LinearSVC baseline classifiers
├── judge_answers.py                LLM-as-judge for the notes' quality
├── eval_prompt.py                  Prompt regression check (run by CI)
├── prompts/system_prompt.md        The system prompt
├── eval/                           CI evaluation set and baseline
├── annotation/                     Draft dataset, labeling page, agreement script
├── evaluate_router.py              Compares routers: LLM calls saved vs messages lost
├── benchmark_models.py             Compares models: F1, latency, cost per 1000 messages
├── evaluate_llm.py                 Runs the LLM over the dataset → llm_results.json
├── evaluate_baseline.py            Trains baseline, compares vs LLM → validation_results.json
├── config.py                       Settings and API keys (from .env)
├── templates/index.html            Chat web interface
├── tests/                          Automated tests (pytest)
├── dataset_200_with answers.json   Labeled evaluation dataset (200 messages)
├── dataset_multilingual.json       English, Russian and Latvian test messages (36)
├── llm_results.json                Saved LLM predictions
├── validation_results.json         Final metrics
└── docs/screenshot.png             README screenshot
```

---

## 🔮 Possible improvements

- Persist conversations and per-user state in a database
- Real multi-user messaging (each browser tab is currently a separate two-person simulation)
- Expanded, more diverse evaluation dataset

---

## 📄 License

Released under the [MIT License](LICENSE).
