# Standard library imports
import os
import json
from datetime import datetime

# Third-party imports
import requests
from tavily import TavilyClient

# Local module imports
from Utilities.utilities import log
from chroma_rag import query_vector_store

def get_curr_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status() # This will raise HTTPError if something goes wrong
    return response.text

def web_search(query):
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

    response = client.search(
        query = query,
        max_results = 5,
        search_depth = "basic"
    )

    results = []

    for result in response.get("results", []):
        results.append({
            "title" : result.get("title"),
            "url" : result.get("url"),
            "content" : result.get("content"),
        })

    return results

def search_knowledge_base(query):
    results = query_vector_store(query)

    log(f"📚 Knowledge Base Search: '{query}':")
    for r in results:
        log(f"   ↳ {r['score']:.2f} - {r['source']} - #{r['chunk_id']}")

    blocks = []
    for r in results:
        source_file_name = r["source"]
        chunk_id = r["chunk_id"]
        chunk_text = r["text"]

        header = f"{source_file_name} #{chunk_id}"
        block = f"{header}\n{chunk_text}"
        blocks.append(block)

    return "\n\n".join(blocks)

# TOOLS = [{}, {}, {}]
TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_curr_time",
            "description" : "Returns the current date and time as a formatted string.",
            "parameters" : {"type" : "object", "properties" : {}},
        }
    },
    {
        "type" :"function",
        "function" : {
            "name" : "get_city_weather",
            "description" : "Returns the current weather for a given city.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "city" : {
                        "type" : "string",
                        "description" : "The name of the city to get the weather for."
                    }
                },
                "required" : ["city"],
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "web_search",
            "description" : "Searches the internet for information about a given query and returns relevant web pages with their titles, URLs, and content.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "query" : {
                        "type" : "string",
                        "description" : "The search query to look up on the internet."
                    }
                },
                "required" : ["query"],
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "search_knowledge_base",
            "description" : "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident "
                            "reports, and travel expense policies. Use it for any question about company policy or documents. "
                            "Returns the most relevant passages with their sources.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "query" : {
                        "type" : "string",
                        "description" : "The user's question, rewritten as a short, self-contained search query."
                    }
                },
                "required" : ["query"],
            }
        }
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_curr_time" : get_curr_time,
    "get_city_weather" : get_city_weather,
    "web_search" : web_search,
    "search_knowledge_base" : search_knowledge_base
}

def run_tool(tool_call):
    function_name = tool_call.function.name # Extract the function's name from every tool call
    function_arguments = {}

    try:
        function_arguments = json.loads(tool_call.function.arguments or "{}") # Extract the stringified json from tool call, then convert it to a dictionary using json.loads()
        log(f"🔧 {function_name}({function_arguments})")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP[function_name] # obtain the actual function from function_name using the map
        result = fn(**function_arguments)
    except Exception as e:
        result = f"Error executing tool '{function_name}': {str(e)}"

    log(f"   ↳ {result}")
    return str(result)