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

calls = {} # index -> tool call object

for chunk in stream:
    if not chunk.choices:
        continue

    delta = chunk.choices[0].delta

    for tool_call in (delta.tool_calls or []):
        obj = calls.setdefault(
            tool_call.index, 
            SimpleNamespace(id = None, function = SimpleNamespace(name = "", arguments = ""))
        )

        if tool_call.id:
            obj.id = tool_call.id
        if tool_call.function and tool_call.function.name:
            obj.function.name += tool_call.function.name
        if tool_call.function and tool_call.function.arguments:
            obj.function.arguments += tool_call.function.arguments

calls_list = []
for key in sorted(calls):
    calls_list.append(calls[key])