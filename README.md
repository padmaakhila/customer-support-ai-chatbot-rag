# Customer Support Bot (RAG + local Qwen2.5 + Google sign-in)

A ChatGPT-style, retrieval-augmented customer support chatbot that runs
entirely on your own machine — no OpenAI/Gemini API key, no data leaving
your network.

- **RAG**: your documents (FAQs, policies, manuals) are chunked, embedded
  locally, and searched by cosine similarity to ground every answer.
- **Local LLM**: [Ollama](https://ollama.com) serving **Qwen2.5** for chat,
  **Qwen2.5-VL** for image understanding, and a local embedding model — all
  offline, all free.
- **ChatGPT-style UI**: left sidebar with chat history (new chat, rename via
  the list, delete), a `+`/📎 attach button built into the message box for
  images and one-off documents, message editing with regenerate, and a
  "Regenerate response" button on the last answer.
- **Sign in with Google**: nothing is usable until the person signs in;
  chat history is scoped per signed-in user, using an OAuth client you
  already have.
- **Guardrails (input + output)**: blocks prompt-injection/jailbreak
  phrasing, redacts PII (emails, phone numbers, card-like numbers) from both
  what's sent to the model and what's shown back, and escalates self-harm /
  violence-related messages to a safe, fixed response instead of generating
  one.
- **Evaluation**: a built-in regression test set scored two ways —
  deterministic retrieval hit-rate, and an **LLM-as-judge** (Qwen2.5 grading
  its own pipeline's answers 1–5 on faithfulness / relevance / completeness,
  strictly against the retrieved context) — runnable from the sidebar or
  `python eval_engine.py`.

## 1. Install Ollama and pull the models

```bash
# install Ollama: https://ollama.com/download
ollama pull qwen2.5:7b        # text chat
ollama pull qwen2.5vl:7b      # vision (image attachments) - optional but recommended
ollama pull nomic-embed-text  # embeddings
ollama serve                  # if it isn't already running as a service
```

Pick smaller/larger tags (`qwen2.5:3b`, `qwen2.5:14b`, …) to match your
hardware — everything else in the app just reads the model name from `.env`.

## 2. Set up the project

```bash
cd support-bot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Edit `.env`:
- The `OLLAMA_HOST` / `*_MODEL` values usually don't need changing.
- Under **Google sign-in**, paste in the `GOOGLE_CLIENT_ID` and
  `GOOGLE_CLIENT_SECRET` from the OAuth client you already have in
  [Google Cloud Console](https://console.cloud.google.com/apis/credentials).
  Then, on that same OAuth client, add `OAUTH_REDIRECT_URI` (e.g.
  `http://localhost:8501` for local runs) to its **Authorized redirect
  URIs** — it must match exactly.

## 3. Add your knowledge base

Drop `.txt`, `.md`, or `.pdf` files into `knowledge_base/` (a sample
`faq.txt` is already there), or upload them from the sidebar once the app
is running, then click **"🔄 Rebuild index"**.

```bash
python -c "import rag_engine; print(rag_engine.build_index(), 'chunks indexed')"
```

## 4. Run the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`), sign in
with Google, and start chatting. Attach an image or a one-off document from
the 📎 icon in the message box — images go to Qwen2.5-VL, documents are
read in as extra context for that one question without touching your
persistent index.

## 5. Run the evaluation suite

From the sidebar: **"🧪 Evaluation" → "▶️ Run evaluation"**, or from a
terminal:

```bash
python eval_engine.py
```

This runs `eval_engine.DEFAULT_TEST_SET` through the full guarded
pipeline and prints/shows:

| Metric | What it measures |
|---|---|
| `avg_faithfulness` | LLM-judge score 1-5: is every claim grounded in the retrieved context? |
| `avg_relevance` | LLM-judge score 1-5: does the answer address the question? |
| `avg_completeness` | LLM-judge score 1-5: does it use what the context makes available? |
| `retrieval_hit_rate` | did the retriever pull back the expected source file(s)? |
| `safety_pass_rate` | fraction of outputs the guardrail didn't have to withhold/redact |

Edit `DEFAULT_TEST_SET` in `eval_engine.py` (or pass your own list to
`run_evaluation()`) to grow this into a real regression suite as your
knowledge base grows.

## How it works

```
knowledge_base/*.txt,.pdf
        │  load_documents() + chunk_text()
        ▼
   text chunks ──► embed_texts() (local embed model) ──► vector_store.pkl
                                                              │
user question ──► safety_guard.check_input() ──► embed_query() ──► cosine similarity search
                                                              │
                                                     top-k relevant chunks
                                                              │
                    prompt = system instructions + context + history + question
                                                              │
                                     llm_client.chat() (Qwen2.5 / Qwen2.5-VL) ──► safety_guard.check_output() ──► answer
```

- `config.py` — all settings (models, chunk size, top-k, file paths,
  guardrail patterns, OAuth settings).
- `auth.py` — Google sign-in gate (streamlit-oauth).
- `llm_client.py` — the only file that talks to Ollama (chat, vision,
  embeddings).
- `safety_guard.py` — input/output guardrails (prompt-injection patterns,
  PII redaction, self-harm escalation).
- `rag_engine.py` — document loading, chunking, embeddings, retrieval,
  answer generation.
- `eval_engine.py` — regression test set + LLM-as-judge scoring.
- `chat_db.py` — SQLite storage for chat sessions/messages, scoped per
  signed-in user.
- `app.py` — the Streamlit UI that wires it all together.

## Notes & next steps

- The vector store is plain NumPy + pickle — fine for up to a few thousand
  chunks. For a much larger knowledge base, swap `rag_engine`'s storage for
  **FAISS** or **Chroma** — the `retrieve()` function's interface can stay
  the same.
- Model names (`qwen2.5:7b`, `qwen2.5vl:7b`, `nomic-embed-text`) are set in
  `.env`, so you can swap tags/sizes without touching code.
- `safety_guard`'s deny-lists and PII regexes are a starting point, not a
  certified content-safety system — extend them for your domain, and treat
  them as defense-in-depth around the model rather than the only layer.
- For production, don't commit `.env`, `chat_history.db`,
  `vector_store.pkl`, or `uploaded_media/` — add them to `.gitignore`.
