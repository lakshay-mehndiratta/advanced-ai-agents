import os

from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

response = client.embeddings.create(
    model = os.getenv("EMBED_MODEL"),
    input = ["I am a developer", "Python is great for AI applications!", "I love programming", "AI is the future of technology"]
)

for i, emb in enumerate(response.data):
    print(f"Embedding {i} length: {len(emb.embedding)}")