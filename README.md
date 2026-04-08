# llm_chat_messenger

A Python chat messenger application with LLM-assisted message annotation.

## Setup

1. `git clone <repo>`
2. `cd llm_chat_messenger`
3. `python -m venv venv`
4. `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
5. `pip install -r requirements.txt`
6. `python -m nltk.downloader stopwords punkt punkt_tab`
7. Copy `.env.example` to `.env` and fill in your `GROQ_API_KEY`
8. `python app.py`
9. Open http://localhost:5000

## Troubleshooting

### ModuleNotFoundError: No module named 'nltk'
This means the wrong virtual environment is active.
Make sure you activate the venv INSIDE the llm_chat_messenger folder:

Windows PowerShell:
  cd "c:\git_projects\LLM AGENT ASSISTED CHAT MESSENGER\llm_chat_messenger"
  .\venv\Scripts\activate
  python demo.py

You should see (venv) at the start of the line AND be inside llm_chat_messenger folder.
Never run python.exe directly by path — always activate venv first.
