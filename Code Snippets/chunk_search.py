import os
import numpy
import json
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

# Get the embedding for a given text using the specified embedding model
def get_embedding(chunks):
    chunks_text = [chunk["text"] for chunk in chunks]

    response = client.embeddings.create(
        model = EMBED_MODEL,
        input = chunks_text
    )

    for i, chunk in enumerate(chunks):
        chunk["embedding"] = response.data[i].embedding

    return chunks

# Get the cosine similarity between two vectors
def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)

# load the documents from the knowledge base folder
def load_documents(folder = KB_FOLDER):
    documents = []

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding = "utf-8") as f:
            documents.append({
                "source" : filename,
                "text" : f.read()
            })

    return documents

# Search for the top_k most relevant chunks based on the query
def search(chunks, query, top_k = 3):
    query_embedding = get_embedding([{"text": query}])[0]["embedding"]

    # Calculate cosine similarity between query and document embeddings
    results = []
    for chunk in chunks:
        score = cosine_similarity(query_embedding, chunk["embedding"])
        results.append({
            "source": chunk["source"],
            "chunk_id" : chunk["chunk_id"],
            "text": chunk["text"],
            "score": float(score),
            "size" : len(chunk["text"])
        })

    # Sort results by score in descending order
    results.sort(key = lambda rec: rec["score"], reverse = True)
    return results[:top_k]

# Create chunks from a single document/file. Chunking Strategy: One Section = One Chunk
def chunk_document(document):
    curr_doc_chunks = []
    chunk_id = 0

    for part in document["text"].split("\n\n"):
        part = part.strip()
        if part:
            curr_doc_chunks.append(
                {
                    "source" : document["source"],
                    "chunk_id" : chunk_id,
                    "text" : part,
                }
            )

            chunk_id += 1

    return curr_doc_chunks

# Create chunks from the documents in the knowledge base
def create_chunks():
    documents = load_documents()
    chunks = []

    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks

# Testing function
def test(user_query, chunks, top_k = 3):
    print(f"User Query: {user_query}")
    results = search(chunks, user_query, top_k)
    print(f"Top {top_k} Results:")

    for r in results:
        print(f" {r['score']:.2f} - {r['source']} - {r['size']} characters")
        print(f"  {r['text']}\n")

# load the documents from the vector store file
def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data["embed_model_used"] != EMBED_MODEL:
        print("Embedding model mismatch! Regenerating embeddings.")
        return None

    return data["chunks"]

def save_vector_store(chunks):
    data = {
        "embed_model_used" : EMBED_MODEL,
        "chunks" : chunks
    }

    with open(VECTOR_STORE_FILE, "w", encoding = "utf-8") as f:
        json.dump(data, f, ensure_ascii = False, indent = 4)

# Testing starts
chunks = []

if os.path.exists(VECTOR_STORE_FILE):
    chunks = load_vector_store()

    if chunks is not None:
        print(f"Loaded {len(chunks)} chunks from the vector store file {VECTOR_STORE_FILE}.")
    else:
        chunks = create_chunks()
        chunks = get_embedding(chunks)
        save_vector_store(chunks)

        print("Regenerated embeddings and updated the vector store.")

else:
    chunks = create_chunks()
    chunks = get_embedding(chunks)
    save_vector_store(chunks)

    print(f"Created and embedded {len(chunks)} chunks and saved to {VECTOR_STORE_FILE}.")

user_query = "What are the benefits of Maternity Leave?"
test(user_query, chunks, 3)