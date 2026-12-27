import os
import numpy
from openai import OpenAI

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

# Get the cosine similarity between two vectors
def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)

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

# Add embeddings into the documents
def add_embedding(documents):
    for document in documents:
        embedding = get_embedding(document["text"])
        document["embedding"] = embedding

    return documents

# Search for the top_k most relevant documents based on the query
def search(documents, query, top_k = 3):
    query_embedding = get_embedding(query)

    # Calculate cosine similarity between query and document embeddings
    results = []
    for document in documents:
        score = cosine_similarity(query_embedding, document["embedding"])
        results.append({
            "source": document["source"],
            "text": document["text"],
            "score": float(score),
            "size" : len(document["text"])
        })

    # Sort results by score in descending order
    results.sort(key = lambda rec: rec["score"], reverse = True)
    return results[:top_k]

# Testing function
def test(user_query, documents, top_k = 3):
    print(f"User Query: {user_query}")
    results = search(documents, user_query, top_k)
    print(f"Top {top_k} Results:")

    for r in results:
        print(f" {r['score']:.2f} - {r['source']} - {r['size']} characters")

# Testing starts
documents = load_documents()
documents = add_embedding(documents)

print(f"Embedded {len(documents)} documents from the knowledge base.")

user_query = "How many days candidate has to accept the offer letter?"
test(user_query, documents, 3)