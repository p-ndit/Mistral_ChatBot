from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from engine import get_response, create_vector_store, extract_text
from database import log_interaction

app = FastAPI()

class Query(BaseModel):
    text: str

@app.post("/ingest")
async def ingest_data(files: list[UploadFile] = File(...)):
    texts = []
    filenames = []
    for file in files:
        content = await file.read()
        text = extract_text(content, file.filename)
        texts.append(text)
        filenames.append(file.filename)
        print(f"  📄 Read file: {file.filename} ({len(text)} chars)")

    create_vector_store(texts)
    return {"status": "Ingested", "files": filenames}

@app.post("/ask")
async def ask_question(query: Query):
    answer = get_response(query.text)
    log_interaction(query.text, answer)   # ✅ Save to MongoDB
    print(f"  💾 Logged to MongoDB: {query.text[:60]}...")
    return {"answer": answer}