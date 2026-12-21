#standard library imports
from cmath import log
import os
from types import SimpleNamespace

# Third - party imports
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from tools import TOOLS, run_tool

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model = os.getenv("MODEL"),
    messages = [{"role" : "user", "content" : "What's the temperature in kurukshetra today?."}],
    tools = TOOLS,
    stream = True,
)

print("🤖 Assistant: ", end="", flush=True)

calls = {} # index -> tool call object

for chunk in stream:
    if not chunk.choices:
        continue

    delta = chunk.choices[0].delta

    for tc in (delta.tool_calls or []):
        obj = calls.setdefault(
            tc.index, 
            SimpleNamespace(id = None, function = SimpleNamespace(name = "", arguments = ""))
        )

        if tc.id:
            obj.id = tc.id
        if tc.function and tc.function.name:
            obj.function.name += tc.function.name
        if tc.function and tc.function.arguments:
            obj.function.arguments += tc.function.arguments

calls_list = []
for key in sorted(calls):
    calls_list.append(calls[key])