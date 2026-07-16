import os
from typing import Annotated, Sequence, TypedDict, Literal
import operator

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

llm = ChatGroq(model="openai/gpt-oss-120b", api_key=os.environ.get("GROQ_API_KEY"), temperature=0)

# Define tools
@tool
def read_it_doc(query: str) -> str:
    """Read internal IT documentation. Use this to answer queries about IT, VPN, laptops, and software."""
    try:
        with open(os.path.join(os.path.dirname(__file__), "data", "it_docs.txt"), "r") as f:
            return f.read()
    except Exception as e:
        return str(e)

@tool
def read_finance_doc(query: str) -> str:
    """Read internal Finance documentation. Use this to answer queries about Finance, budget, reimbursement, and payroll."""
    try:
        with open(os.path.join(os.path.dirname(__file__), "data", "finance_docs.txt"), "r") as f:
            return f.read()
    except Exception as e:
        return str(e)

web_search = DuckDuckGoSearchRun()

# Define Agents
it_system_prompt = "You are an IT specialist agent. Use your tools to answer IT questions. Do not answer non-IT questions."
it_agent = create_react_agent(llm, tools=[read_it_doc, web_search], prompt=it_system_prompt)

finance_system_prompt = "You are a Finance specialist agent. Use your tools to answer Finance questions. Do not answer non-Finance questions."
finance_agent = create_react_agent(llm, tools=[read_finance_doc, web_search], prompt=finance_system_prompt)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str

def supervisor_node(state: AgentState):
    """Router node to decide whether to send query to IT or Finance"""
    messages = state["messages"]
    
    # We ask the LLM to route by calling a tool
    class Route(BaseModel):
        department: Literal["IT", "Finance"] = Field(description="The department to route to")
    
    class RouterTool(BaseModel):
        """Route the user's query to the correct department."""
        route: Route
    
    supervisor_prompt = SystemMessage(content="""You are a supervisor agent routing user queries.
If the query is about IT, hardware, software, VPN, etc., route to IT.
If the query is about finance, budget, reimbursement, payroll, etc., route to Finance.
Call the route tool to make your decision.""")
    
    # bind the tool
    llm_with_tool = llm.bind_tools([RouterTool], tool_choice="RouterTool")
    
    # invoke
    try:
        res = llm_with_tool.invoke([supervisor_prompt] + list(messages))
        tool_calls = res.tool_calls
        if tool_calls:
            department = tool_calls[0]["args"]["route"]["department"]
            return {"next": department}
        else:
            return {"next": "IT"} # default fallback
    except Exception as e:
        print("Supervisor routing error:", e)
        return {"next": "IT"} # default fallback

def it_node(state: AgentState):
    result = it_agent.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

def finance_node(state: AgentState):
    result = finance_agent.invoke({"messages": state["messages"]})
    return {"messages": result["messages"]}

# Define the graph
workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("IT", it_node)
workflow.add_node("Finance", finance_node)

workflow.add_edge(START, "supervisor")

workflow.add_conditional_edges(
    "supervisor",
    lambda state: state["next"],
    {
        "IT": "IT",
        "Finance": "Finance"
    }
)

workflow.add_edge("IT", END)
workflow.add_edge("Finance", END)

graph = workflow.compile()

def process_query(query: str):
    """Helper function to process a query and return the final answer."""
    inputs = {"messages": [HumanMessage(content=query)]}
    final_state = graph.invoke(inputs)
    # the last message contains the answer
    messages = final_state["messages"]
    return messages[-1].content
