from pymongo import MongoClient
from datetime import datetime

client = MongoClient("mongodb://localhost:27017/")
db = client["rag_db"]
collection = db["logs"]

def log_interaction(query: str, answer: str):
    collection.insert_one({
        "query": query,
        "answer": answer,
        "timestamp": datetime.utcnow()
    })