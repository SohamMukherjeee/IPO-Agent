
import operator
from typing import TypedDict,Annotated
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from tools import get_financial_details, get_ipo_details,get_gmp,get_subscription_details
from dotenv import load_dotenv
_=load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage],operator.add]

llm_tool=ChatOpenAI(model="gpt-4",temperature=0).bind_tools([get_ipo_details, get_gmp, get_subscription_details,get_financial_details])
TOOLS = {
    "get_ipo_details": get_ipo_details,
    "get_gmp": get_gmp,
    "get_subscription_details": get_subscription_details,
    "get_financial_details": get_financial_details,
}
def call_llm(state:AgentState):
    response=llm_tool.invoke(state["messages"])
    return {"messages": [response]}

def tools_invoke(state:AgentState):
    tool_calls=state["messages"][-1].tool_calls
    results=[]
    print("\n----------Tool calls----------")
    print(tool_calls)
    for tool_call in tool_calls:

        tool = TOOLS[tool_call["name"]]
        print(f"\n----------Calling tool: {tool}----------")
        result = tool.invoke(
            tool_call["args"]
        )
        print(f"----------Result: {result}----------")
        results.append(
            ToolMessage(
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
                content=str(result)
            )
        )


    return {
        "messages": results
    }

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools_invoke"
    return END


agent=StateGraph(AgentState)

agent.add_node("call_llm",call_llm)
agent.add_node("tools_invoke",tools_invoke)
agent.set_entry_point("call_llm")
agent.add_conditional_edges("call_llm",should_continue)
agent.add_edge(
    "tools_invoke",
    "call_llm"
)

graph=agent.compile()


# if __name__ == "__main__":

#     result = graph.invoke({
#         "messages": [
#             HumanMessage(
#                 content="Tell me about the ABC IPO"
#             )
#         ]
#     })

#     for message in result["messages"]:
#         print("\n--------------------")
#         print(type(message).__name__)
#         print("--------------------")
#         print(message)