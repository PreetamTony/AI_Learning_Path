import os
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

llm = ChatGroq(model="openai/gpt-oss-120b", api_key=os.environ.get("GROQ_API_KEY"))

print("Testing structured output...")
class Route(BaseModel):
    next: str

try:
    router = llm.with_structured_output(Route)
    res = router.invoke("Should I route this to IT or Finance? The question is about VPN.")
    print("Router result:", res)
except Exception as e:
    print("Structured Output Error:", e)

print("Testing tool calling...")
@tool
def dummy_tool(x: int) -> int:
    """Adds 1"""
    return x + 1

try:
    llm_with_tool = llm.bind_tools([dummy_tool])
    res = llm_with_tool.invoke("What is 1 + 1 using the tool?")
    print("Tool call result:", res.tool_calls)
except Exception as e:
    print("Tool Calling Error:", e)
