#standard library imports
import os

# Third - party imports
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model = os.getenv("MODEL"),
    messages = [{"role" : "user", "content" : "What is the capital of France?"}],
    stream = True,
)

label_printed = False
for chunk in stream:
    if not chunk.choices:
        continue

    piece = chunk.choices[0].delta.content

    if not label_printed and piece:
        print("🤖 Assistant: ", end="", flush=True)
        label_printed = True

    if piece:
        print(piece, end="", flush=True)