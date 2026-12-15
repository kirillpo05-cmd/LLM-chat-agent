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
```

Optionally create a `.env` file in the project root (see `.env.example`). Providers are tried in the order of `LLM_PROVIDERS`; the default is `ollama` only, so nothing is paid for. To use the cloud model, set for example `LLM_PROVIDERS=openrouter` or `LLM_PROVIDERS=ollama,openrouter`:

```
OLLAMA_MODEL=qwen3.5:4b
LLM_PROVIDERS=ollama
LLM_ASSISTED_CHAT_MESSENGER=your_openrouter_key_here
GROQ_API_KEY=your_api_key_here
FIREWORKS_API_KEY=your_api_key_here
```

NLTK tokenizer data (`punkt`, `punkt_tab`) downloads automatically on first run.

```bash
python app.py
```

Open `http://localhost:5000` and start chatting — the agent annotates each message as it arrives.

---

## 📁 Project structure

```
.
├── app.py                          Flask app: / (UI), /send (analyze a message), /reset
├── preprocessing.py                MessagePreprocessor: normalization, tokenization, filtering
├── context_window.py               ContextWindowBuilder: bounded recent-message history
├── llm_processor.py                LLMProcessor: system prompt, LLM call + JSON validation
├── annotation_renderer.py          Renders the final annotation string
├── baseline.py                     TF-IDF + LinearSVC baseline classifiers
├── evaluate_llm.py                 Runs the LLM over the dataset → llm_results.json
├── evaluate_baseline.py            Trains baseline, compares vs LLM → validation_results.json
├── config.py                       Settings and API keys (from .env)
├── templates/index.html            Chat web interface
├── dataset_200_with answers.json   Labeled evaluation dataset (200 messages)
├── llm_results.json                Saved LLM predictions
├── validation_results.json         Final metrics
└── docs/screenshot.png             README screenshot
```

---

## 🔮 Possible improvements

- Persist conversations and per-user state in a database
- Multi-user / multi-room messaging instead of a single session
- Streaming responses for lower perceived latency
- Caching of explanations across conversations
- Expanded, more diverse evaluation dataset

---

## 📄 License

Released under the [MIT License](LICENSE).
