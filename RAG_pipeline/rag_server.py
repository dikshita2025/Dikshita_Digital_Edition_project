from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import json

# --- Your Custom Modules ---
import open_ai
import numpy as np
import langchain_intergration
import vector_Database3
from text_audio1 import speak

# --- Initialize FastAPI app ---
app = FastAPI()

# Optional: Allow your frontend to call this API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Initialize your OpenAI and other objects ---
myopen_ai = open_ai.open_ai_integration(
    api_key="your api key",
    api_version="your api version ",
    azure_endpoint="your azure end point",
    model="gpt-35-turbo",
    embedding_model="text-embedding-3-large"
)
langchain_obj = langchain_intergration.langchain_intergrate()
vec_obj = vector_Database3.vec_database()

# --- Load and embed your documents once at startup ---
folder_path = "/Users/dikshitamustoori/Desktop/daily_summary"
text_chunks = []

print("Loading documents and creating embeddings...")

for i in range(1, 11):
    file_path = os.path.join(folder_path, f"day{i}.json")
    with open(file_path, "r") as f:
        json_data = json.load(f)
    user_input_text = json_data.get("summary", "")
    date = json_data.get("date", f"day{i}")
    chunks = langchain_obj.make_chunks(user_input_text)

    for chunk in chunks:
        text_chunks.append({
            "text": chunk,
            "metadata": {
                "date": date,
                "user": json_data.get("user", "unknown")
            }
        })

embedded_data = []
for chunk in text_chunks:
    response = myopen_ai.create_embedding(chunk["text"])
    embedding_vector = response.data[0].embedding
    embedded_data.append({
        "embedding": embedding_vector,
        "text": chunk["text"],
        "metadata": chunk["metadata"]
    })

vec_obj.store_in_database(embedded_data)

print("Embeddings ready.")

# --- Request body schema ---
class QueryRequest(BaseModel):
    query: str

# --- API endpoint ---
@app.post("/api/query")
def query_endpoint(request: QueryRequest):
    user_query = request.query.strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")

    # Embed the query
    query_embedded = myopen_ai.create_embedding(user_query)
    query_embedded_vector = query_embedded.data[0].embedding

    # Retrieve top-k relevant chunks
    k = 2
    vec_obj.search_in_database(query_embedded_vector, k, user_query)

    # Generate final answer
    final_response = vec_obj.answer_query_with_llm(user_query, k)

    # Optionally: speak the response on the server
    # speak(final_response)

    return {"response": final_response}
