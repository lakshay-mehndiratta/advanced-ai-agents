import os
import json
from openai import OpenAI

import chromadb
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

# Get the embedding for a given text using the specified embedding model
def get_embedding(text):
    response = client.embeddings.create(
        model = EMBED_MODEL,
        input = text
    )

    return response.data[0].embedding

# Create chunks from a single document/file. Chunking Strategy: One Section = One Chunk
def chunk_document(document):
    source = document["source"]
    chunk_id = "0"
    content = document["content"]

    chunks = []

    for section in content.split("\n\n"):
        section = section.strip()
        if section:
            chunks.append({
                "id" : source + "_" + chunk_id,
                "content" : section
            })

            chunk_id = str(int(chunk_id) + 1)

    return chunks

def load_documents():
    documents = []

    for filename in os.listdir(KB_FOLDER):
        if filename.endswith(".txt"):
            filepath = os.path.join(KB_FOLDER, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            documents.append({
                "source" : filename,
                "content" : content
            })

    return documents

# Create chunks from the documents in the knowledge base
def create_chunks():
    documents = load_documents()

    chunks = []
    for document in documents:
        document_chunks = chunk_document(document)
        chunks.extend(document_chunks)

    return chunks

def add_embeddings(chunks):
    # Extract IDs and contents from the chunks
    for chunk in chunks:
        chunk["embedding"] = get_embedding(chunk["content"])

    return chunks

chunks = create_chunks()
chunks = add_embeddings(chunks)

ids = []
chunk_contents = []
chunk_embeddings = []
for chunk in chunks:
    ids.append(chunk["id"])
    chunk_contents.append(chunk["content"])
    chunk_embeddings.append(chunk["embedding"])

# Get embeddings for each chunk and store them in the vector database
chroma = chromadb.PersistentClient()

chroma_collection = chroma.get_or_create_collection(
    name = "zorvex_technology",
    configuration = {
        "hnsw": {
            "space" : "cosine",
        }
    }
)

chroma_collection.upsert(
    ids=ids,
    documents=chunk_contents,
    embeddings=chunk_embeddings
)

def query_vector_store(query):
    query_embedding = get_embedding(query)

    results = chroma_collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    formatted_results = []

    for chunk_id, document, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0]
    ):
        source, chunk_number = chunk_id.rsplit("_", 1)

        formatted_results.append({
            "source": source,
            "chunk_id": chunk_number,
            "text": document,
            "score": 1 - distance
        })

    return formatted_results