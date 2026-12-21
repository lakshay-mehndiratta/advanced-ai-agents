#standard library imports
import os
from types import SimpleNamespace

# Third - party imports
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# Local module imports
from tools import TOOLS, get_curr_time, run_tool
from Utilities.utilities import log

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

messages = []

messages.append(
    {
        "role" : "system",
        "content" : f"You are a helpful AI assistant. Current date and time: {get_curr_time()}. Always respond within 100 words. Use tools only when asked about tasks like checking the weather, getting the current time, or performing other informational queries. Don't write the number of words in your response."
    }
)

def stream_chat(history):
    stream = client.chat.completions.create(
        model = os.getenv("MODEL"),
        messages = history,
        tools = TOOLS,
        stream = True
    )

    full_response = ""
    calls = {}
    label_printed = False

    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            #1. Content Streaming: Do we have message (content) from the LLM?
            if delta.content:
                if not label_printed:
                    print("🤖 Assistant: ", end="", flush=True)
                    label_printed = True

                print(delta.content, end="", flush=True)
                full_response += delta.content

            #2. Tool Calls
            if delta.tool_calls:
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

    except KeyboardInterrupt:
        print(f"\n\n\033[91mResponse generation stopped by you.\033[0m")
        calls = {}


    if label_printed:
        print() # Print a newline after the assistant's response

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])

    return full_response, calls_list


def build_tool_calls_payload(tool_calls):
    """
    Converts our collected tool calls into a dictionary format that the API expects inside the assistant's response message.
    """

    payload = []
    for tc in tool_calls:
        tool_call_dict = {
            "id" : tc.id,
            "function" : {
                "name" : tc.function.name,
                "arguments" : tc.function.arguments
            }
        }

        payload.append(tool_call_dict)

    return payload

max_steps = 10 # Maximum number of steps allowed in a single response from the LLM. This is to prevent infinite loops and excessive tool calls.

while True:
    user_input = input("😎 Lakshay: ")

    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break

    messages.append(
        {
            "role" : "user",
            "content" : user_input
        }
    )

    for step in range(max_steps): # Limit the number of steps to prevent infinite loops
        full_response, tool_calls = stream_chat(messages)
    
        #msg = LLM_response.choices[0].message

        if not tool_calls: # If the LLM response does not contain any tool calls, break the loop and return the response to the user
            break

        log(f"Step {step + 1}: model requested {len(tool_calls)} tool call(s).")

        messages.append({
            "role" : "assistant",
            "content" : full_response,
            "tool_calls" : build_tool_calls_payload(tool_calls)
        })

        # Process each tool call in the LLM's response
        for tool_call in tool_calls:
            result = run_tool(tool_call)
            messages.append(
                {
                    "role" : "tool",
                    "tool_call_id" : tool_call.id,
                    "content" : str(result)
                }
            )

    else:
        # Ran out of steps, The model never gave the final response
        fallback = "Sorry, I couldn't finish this within the allowed number of steps. Please try again."
        messages.append(
            {
                "role" : "assistant",
                "content" : fallback
            }
        )

        print(f"\n\033[91m{fallback}\033[0m")
        continue

    messages.append(
        {
            "role" : "assistant",
            "content" : full_response,
        }
    )