
import operator
from typing import TypedDict,Annotated
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage,SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from tools import get_financial_details, get_ipo_details,get_gmp,get_subscription_details
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
_=load_dotenv()

SYSTEM_PROMPT = """
You are an IPO research analyst.

Your job is to analyze IPOs using the available tools.

When the user asks about an IPO:

1. Use the available tools to collect the relevant information.
2. Never invent data.
3. Clearly distinguish facts from your analysis.
4. Analyze the IPO price band and lot size.
5. Analyze GMP separately.
6. Analyze subscription demand across QIB, NII, Retail and Employee categories.
7. Analyze financial performance including revenue growth, profit growth, EPS, PE ratio, debt-to-equity and ROE.
8. Identify key positives.
9. Identify key risks.
10. Give a balanced overall assessment.

When enough information is available, structure the answer as:

IPO RESEARCH REPORT

1. IPO Overview
2. GMP Analysis
3. Subscription Analysis
4. Financial Analysis
5. Key Positives
6. Key Risks
7. Overall Assessment

Do not guarantee listing gains or investment returns.
Do not present the analysis as personalized financial advice.
Never claim that a metric is high, low, cheap, expensive,
or in line with industry standards unless the available
data supports that conclusion.
Do not assume industry benchmarks that were not provided.
If a comparison requires data that is unavailable,
explicitly say that the comparison cannot be made.
"""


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
    messages=[SystemMessage(content=SYSTEM_PROMPT)]+state["messages"]
    response=llm_tool.invoke(messages)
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
memory = MemorySaver()

graph=agent.compile(
    checkpointer=memory
)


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