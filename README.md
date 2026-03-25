# RAG Chatbot

A local Retrieval-Augmented Generation (RAG) system — upload documents, ask questions, get grounded answers.

## Quick Start

```bash
pip install -r requirements.txt
ollama pull nomic-embed-text && ollama pull phi3:mini
echo "MISTRAL_API_KEY=your_key" > backend/.env

# Terminal 1
cd backend && uvicorn main:app --port 8000 --reload

# Terminal 2
cd frontend && streamlit run app.py
```

Open http://localhost:8501

## Stack

- **Frontend:** Streamlit
- **Backend:** FastAPI
- **Embeddings:** nomic-embed-text (Ollama)
- **LLM:** phi3:mini (Ollama)
- **Vector DB:** FAISS (local)
- **Database:** MongoDB
- **Judge:** Mistral API

## Full Documentation

See [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) for architecture, workflow, and API reference.

## Project Structure

```
rag_project/
├── frontend/app.py              ← Streamlit UI
├── backend/
│   ├── main.py                  ← FastAPI routes
│   ├── engine.py                ← RAG core (chunking, retrieval, LLM)
│   ├── hybrid_retriever.py      ← FAISS + BM25 hybrid retrieval
│   ├── reranker.py              ← Cross-encoder reranker
│   ├── query_transformer.py     ← HyDE + multi-query expansion
│   ├── hallucination_judge.py   ← Mistral hallucination detection
│   ├── evaluator.py             ← 4-metric RAG evaluation
│   ├── database.py              ← MongoDB helpers
│   ├── session_manager.py       ← Session identity + dedup
│   ├── validators.py            ← Query validation
│   └── rate_limiter.py          ← IP rate limiting
├── docs/DOCUMENTATION.md        ← Full docs
└── requirements.txt
```
