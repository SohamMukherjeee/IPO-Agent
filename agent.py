
import operator
from typing import TypedDict,Annotated
from langchain_core import messages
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
    intent: str

llm_tool=ChatOpenAI(model="gpt-4",temperature=0).bind_tools([get_ipo_details, get_gmp, get_subscription_details,get_financial_details])

intent_llm=ChatOpenAI(model="gpt-4",temperature=0)

TOOLS = {
    "get_ipo_details": get_ipo_details,
    "get_gmp": get_gmp,
    "get_subscription_details": get_subscription_details,
    "get_financial_details": get_financial_details,
}

def classify_intent(state:AgentState):
    prompt = """
    Classify the user's IPO-related request into exactly one category.

    Categories:

    - listing_gains
    - long_term
    - valuation
    - general

    Examples:

    "Should I apply for listing gains?"
    → listing_gains

    "Is this IPO good for a 5 year investment?"
    → long_term

    "Is this IPO expensive?"
    → valuation

    "Tell me about this IPO"
    → general

    Return ONLY the category name.
    """
    messages = [
        SystemMessage(content=prompt)
    ] + state["messages"]

    response = intent_llm.invoke(messages)

    intent = response.content.strip().lower()

    return {
        "intent": intent
    }

# def classify_intent(state: AgentState):

#     prompt = """
#     Classify the user's IPO-related request into exactly one category.

#     Categories:

#     - listing_gains
#     - long_term
#     - valuation
#     - general

#     Return ONLY the category name.
#     """

#     messages = [
#         SystemMessage(content=prompt)
#     ] + state["messages"]

#     response = intent_llm.invoke(messages)

#     intent = response.content.strip().lower()

#     print(f"\n----------Intent: {intent}----------")

#     return {
#         "intent": intent
#     }


def call_llm(state:AgentState):
    intent = state["intent"]

    if intent == "listing_gains":
        llm = listing_llm

    elif intent == "long_term":
        llm = long_term_llm

    elif intent == "valuation":
        llm = valuation_llm

    else:
        llm = general_llm

    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }

def make_llm(tools):
    return ChatOpenAI(model="gpt-4", temperature=0).bind_tools(tools)

listing_llm = make_llm([get_gmp, get_subscription_details])
long_term_llm = make_llm([get_ipo_details, get_financial_details])
valuation_llm = make_llm([get_financial_details])
general_llm = make_llm([get_ipo_details, get_gmp, get_subscription_details, get_financial_details])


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

def route_intent(state:AgentState):
    intent=state["intent"]

    if intent == "listing_gains":
        return "listing_gains"
    elif intent == "long_term":
        return "long_term"
    elif intent == "valuation":
        return "valuation"

    return "general"

def listing_gains_analysis(state: AgentState):

    print("---------- Listing Gains Analysis ----------")

    return {
        "messages": [
            SystemMessage(
            content="""
            Analyze the IPO specifically for listing gains.

            Focus only on:
            - GMP
            - Subscription demand

            GMP is an unofficial market indicator.
            Do not treat GMP as a prediction or guarantee of listing gains.
            Explain that actual listing performance can differ substantially.
            Do not analyze long-term fundamentals.
            Do not make guaranteed return claims.
            """
            )]
    }

def long_term_analysis(state: AgentState):

    print("---------- Long Term Analysis ----------")

    return {
        "messages": [
            SystemMessage(
                content="""
                Analyze this IPO specifically for long-term investment.

                Focus on:
                - Revenue growth
                - Profit growth
                - EPS
                - ROE
                - Debt-to-equity
                - PE ratio

                Do not claim that the IPO is a good investment
                unless the available data supports that conclusion.
                """
            )
        ]
    }

def valuation_analysis(state: AgentState):

    print("---------- Valuation Analysis ----------")

    return {
        "messages": [
            SystemMessage(
                content="""
                Analyze this IPO specifically from a valuation perspective.

                Focus on:
                - PE ratio
                - EPS
                - Revenue growth
                - Profit growth

                Do not compare with industry peers unless peer data
                is actually available.
                """
            )
        ]
    }

def general_analysis(state: AgentState):

    print("---------- General Analysis ----------")

    return {
        "messages": [
            SystemMessage(
                content="""
                Provide a balanced general IPO analysis.

                Cover:
                - IPO details
                - GMP
                - Subscription
                - Financials
                - Key positives
                - Key risks

                Do not invent information.
                """
            )
        ]
    }

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools_invoke"
    return END


agent=StateGraph(AgentState)

agent.add_node("call_llm",call_llm)
agent.add_node("tools_invoke",tools_invoke)
agent.add_node("classify_intent",classify_intent)
agent.add_node("listing_gains_analysis",listing_gains_analysis)
agent.add_node("long_term_analysis",long_term_analysis)
agent.add_node("valuation_analysis",valuation_analysis)
agent.add_node("general_analysis",general_analysis)

agent.set_entry_point("classify_intent")

agent.add_conditional_edges(
    "classify_intent",
    route_intent,
    {
        "listing_gains": "listing_gains_analysis",
        "long_term": "long_term_analysis",
        "valuation": "valuation_analysis",
        "general": "general_analysis"
    }
)
agent.add_edge(
    "listing_gains_analysis",
    "call_llm"
)
agent.add_edge(
    "long_term_analysis",
    "call_llm"
)
agent.add_edge(
    "valuation_analysis",
    "call_llm"
)
agent.add_edge(
    "general_analysis",
    "call_llm"
)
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