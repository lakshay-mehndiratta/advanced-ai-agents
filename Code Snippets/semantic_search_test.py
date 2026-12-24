import os
import numpy

from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

def get_embeddings(text):
    response = client.embeddings.create(
        model = os.getenv("EMBED_MODEL"),
        input = text
    )

    return response.data[0].embedding

def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    print(f"Dot product: {dot_product}")
    magnitude_A = numpy.linalg.norm(A)
    print(f"Magnitude A: {magnitude_A}")
    magnitude_B = numpy.linalg.norm(B)
    print(f"Magnitude B: {magnitude_B}")

    return dot_product / (magnitude_A * magnitude_B)

text1 = "Python is a programming language."
text2 = "Python is used to wrtie AI related code snippets."
text3 = "I love eating Apples every morning."

embedding1 = get_embeddings(text1)
embedding2 = get_embeddings(text2)
embedding3 = get_embeddings(text3)

similarity_1_2 = cosine_similarity(embedding1, embedding2)
similarity_1_3 = cosine_similarity(embedding1, embedding3)

print(f"Similarity between text1 and text2: {similarity_1_2}")
print(f"Similarity between text1 and text3: {similarity_1_3}")