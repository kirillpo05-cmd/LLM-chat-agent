# LLM Agent Assisted Chat Messenger

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Flask](https://img.shields.io/badge/Web-Flask-lightgrey)
![LLM](https://img.shields.io/badge/LLM-Llama%203.3%2070B-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Thesis](https://img.shields.io/badge/Thesis-RTU%202026-red)

A chat messenger with an embedded LLM agent that helps the **recipient** understand
incoming messages in real time. For every message, the agent detects whether it
contains a **question** (and answers it) or **complex content** such as jargon,
acronyms, or domain-specific terms (and explains them in plain language) — using
the recent conversation as context and remembering terms it has already explained.

> Developed as a Bachelor thesis project at Riga Technical University (2026).

---

## What it does

When a new message arrives, the agent analyzes it and produces a short, helpful
annotation for the reader:

- **Question detection & answering** — recognizes direct and indirect questions and
  generates a concise answer (1–3 sentences), using prior messages when the answer
  is already in the conversation.
- **Complex-content detection & explanation** — flags technical terms, acronyms,
  and specialized vocabulary a non-specialist might not know, and explains them
  simply.
- **Context awareness** — keeps a bounded window of recent messages so answers
  take the conversation into account.
- **No repeated explanations** — tracks already-explained terms and skips them.
- **Multilingual** — replies in the same language as the incoming message.

The agent returns a structured JSON result (`has_question`, `question_answer`,
`has_complex_content`, `complex_content_answer`, `explained_terms`), which is then
rendered into the annotation shown to the user.

---

## How it works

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

---

## Tech stack

- **Language:** Python
- **Web:** Flask (REST endpoints + HTML/JS chat UI)
- **LLM:** Llama 3.3 70B via Groq, with Fireworks AI and OpenRouter as fallbacks
- **NLP preprocessing:** NLTK
- **Evaluation / ML baseline:** scikit-learn (TF-IDF + LinearSVC),
  sentence-transformers (semantic answer-quality scoring)

---

## Project structure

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
└── requirements.txt
```

---

## Getting started

### Prerequisites
- Python 3.10+
- A Groq API key (free tier works). Fireworks AI / OpenRouter keys are optional fallbacks.

### Installation

```bash
git clone https://github.com/kirillpo05-cmd/LLM-chat-agent.git
cd LLM-chat-agent
```

Create and activate a virtual environment:

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root and add your API key(s):

```
GROQ_API_KEY=your_api_key_here
# optional fallbacks
FIREWORKS_API_KEY=your_api_key_here
OPENROUTER_API_KEY=your_api_key_here
```

The required NLTK tokenizer data (`punkt`, `punkt_tab`) is downloaded automatically
on first run — no manual step needed.

### Run the app

```bash
python app.py
```

Open `http://localhost:5000` in your browser and start chatting — the agent
annotates each message as it arrives.

---

## Evaluation

A core part of the thesis is measuring whether an LLM actually outperforms a
classical machine-learning baseline on this task.

**Method**
- A hand-labeled dataset of **200 messages** (`dataset_200_with answers.json`), each annotated with `has_question`,
  `has_complex_content`, and an `expected_answer`.
- **Baseline:** TF-IDF features + Linear SVM, one classifier per label.
- **LLM:** Llama 3.3 70B with the structured prompt.
- **Metrics:** precision, recall, and F1 for both detection tasks; answer quality
  measured as cosine similarity between the generated answer and the expected
  answer using sentence-transformer embeddings.

Reproduce the results:

```bash
python evaluate_llm.py        # generates llm_results.json
python evaluate_baseline.py   # trains baseline, computes metrics -> validation_results.json
```

**Results**

| Task | Metric | Baseline (TF-IDF + SVM) | LLM (Llama 3.3 70B) |
|------|--------|:-----------------------:|:-------------------:|
| Question detection | F1 | 0.87 | **0.98** |
| Complex-content detection | F1 | 0.92 | **0.99** |
| Answer quality | Avg. cosine similarity | — | **0.85** |

The LLM outperforms the baseline on both detection tasks while also producing
high-quality natural-language answers and explanations.

---

## Possible improvements

- Persist conversations and per-user state in a database.
- Multi-user / multi-room messaging instead of a single session.
- Streaming responses for lower perceived latency.
- Caching of explanations across conversations.
- Expanded, more diverse evaluation dataset.

---

## License

Released under the [MIT License](LICENSE).
