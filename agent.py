
import operator
from typing import TypedDict,Annotated
from pydantic import BaseModel, Field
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
Do not calculate or interpret derived valuation metrics
using external benchmarks unless the necessary benchmark
data is explicitly available from the tools.
"""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage],operator.add]
    intent: str
    company: str
    ipo_details: dict
    gmp: int
    subscription: dict
    financials: dict

class IntentResult(BaseModel):
    intent: str = Field(
        description="The user's IPO analysis intent"
    )

    company: str = Field(
        description="The IPO company mentioned by the user"
    )

    
llm_tool=ChatOpenAI(model="gpt-5",temperature=0).bind_tools([get_ipo_details, get_gmp, get_subscription_details,get_financial_details])

intent_llm=ChatOpenAI(model="gpt-5",temperature=0).with_structured_output(IntentResult)

TOOLS = {
    "get_ipo_details": get_ipo_details,
    "get_gmp": get_gmp,
    "get_subscription_details": get_subscription_details,
    "get_financial_details": get_financial_details,
}

def classify_intent(state: AgentState):

    prompt = """
    Classify the user's IPO-related request.

    intent must be exactly one of:

    - listing_gains
    - long_term
    - valuation
    - general

    Also identify the IPO company.
    """

    messages = [
        SystemMessage(content=prompt)
    ] + state["messages"]

    response = intent_llm.invoke(messages)

    print("\n----------Classifier Response----------")
    print(response)

    print(f"----------Intent: {response.intent}----------")
    print(f"----------Company: {response.company}----------")

    return {
        "intent": response.intent,
        "company": response.company
    }

def get_listing_data(state: AgentState):

    company = state["company"]

    print("\n---------- Getting Listing Data ----------")

    gmp = get_gmp.invoke({
        "company": company
    })

    subscription = get_subscription_details.invoke({
        "company": company
    })

    print(f"GMP: {gmp}")
    print(f"Subscription: {subscription}")

    return {
        "gmp": gmp,
        "subscription": subscription
    }
def get_long_term_data(state: AgentState):

    company = state["company"]

    print("\n---------- Getting Long Term Data ----------")

    ipo_details = get_ipo_details.invoke({
        "company": company
    })

    financials = get_financial_details.invoke({
        "company": company
    })

    print(f"IPO Details: {ipo_details}")
    print(f"Financials: {financials}")

    return {
        "ipo_details": ipo_details,
        "financials": financials
    }

def get_valuation_data(state: AgentState):

    company = state["company"]

    print("\n---------- Getting Valuation Data ----------")

    financials = get_financial_details.invoke({
        "company": company
    })

    print(f"Financials: {financials}")

    return {
        "financials": financials
    }

def get_general_data(state: AgentState):

    company = state["company"]

    print("\n---------- Getting General Data ----------")

    ipo_details = get_ipo_details.invoke({
        "company": company
    })

    gmp = get_gmp.invoke({
        "company": company
    })

    subscription = get_subscription_details.invoke({
        "company": company
    })

    financials = get_financial_details.invoke({
        "company": company
    })

    print(f"IPO Details: {ipo_details}")
    print(f"GMP: {gmp}")
    print(f"Subscription: {subscription}")
    print(f"Financials: {financials}")

    return {
        "ipo_details": ipo_details,
        "gmp": gmp,
        "subscription": subscription,
        "financials": financials
    }

def call_llm(state: AgentState):

    intent = state["intent"]

    if intent == "listing_gains":

        prompt = """
        Analyze the IPO specifically for listing gains.

        Focus only on:
        - GMP
        - Subscription demand

        GMP is an unofficial market indicator.
        Do not treat GMP as a prediction or guarantee of listing gains.
        Explain that actual listing performance can differ substantially.

        Do not analyze long-term fundamentals.
        Do not make guaranteed return claims.
        Do not ask the user for additional IPO data.
        Use the IPO data stored in the state.
        """

        llm = listing_llm

    elif intent == "long_term":

        prompt = """
        Analyze this IPO specifically for long-term investment.

        Focus on:
        - Revenue growth
        - Profit growth
        - EPS
        - ROE
        - Debt-to-equity
        - PE ratio
        """

        llm = long_term_llm

    elif intent == "valuation":

        prompt = """
        Analyze this IPO specifically from a valuation perspective.

        Focus on:
        - PE ratio
        - EPS
        - Revenue growth
        - Profit growth
        """

        llm = valuation_llm

    else:

        prompt = """
        Provide a balanced general IPO analysis covering:
        - IPO details
        - GMP
        - Subscription
        - Financials
        """

        llm = general_llm

    messages = [
        SystemMessage(content=prompt),
        HumanMessage(
            content=f"""
            Company: {state["company"]}

            IPO Details: {state.get("ipo_details")}
            GMP: {state.get("gmp")}
            Subscription: {state.get("subscription")}
            Financials: {state.get("financials")}
            """
        )
    ]

    response = llm.invoke(messages)

    return {
        "messages": [response]
    }

def make_llm(tools):
    return ChatOpenAI(model="gpt-5", temperature=0).bind_tools(tools)

listing_llm = make_llm([])
long_term_llm = make_llm([])
valuation_llm = make_llm([])
general_llm = make_llm([])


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



agent=StateGraph(AgentState)

agent.add_node("call_llm",call_llm)
agent.add_node("classify_intent",classify_intent)
agent.add_node("get_listing_data", get_listing_data)
agent.add_node("get_long_term_data", get_long_term_data)
agent.add_node("get_valuation_data", get_valuation_data)
agent.add_node("get_general_data", get_general_data)
agent.add_node("listing_gains_analysis",listing_gains_analysis)
agent.add_node("long_term_analysis",long_term_analysis)
agent.add_node("valuation_analysis",valuation_analysis)
agent.add_node("general_analysis",general_analysis)

agent.set_entry_point("classify_intent")

agent.add_conditional_edges(
    "classify_intent",
    route_intent,
    {
        "listing_gains": "get_listing_data",
        "long_term": "get_long_term_data",
        "valuation": "get_valuation_data",
        "general": "get_general_data"
    }
)

agent.add_edge(
    "get_listing_data",
    "listing_gains_analysis"
)

agent.add_edge(
    "listing_gains_analysis",
    "call_llm"
)
agent.add_edge(
    "get_long_term_data",
    "long_term_analysis"
)
agent.add_edge(
    "long_term_analysis",
    "call_llm"
)
agent.add_edge(
    "get_valuation_data",
    "valuation_analysis"
)

agent.add_edge(
    "valuation_analysis",
    "call_llm"
)
agent.add_edge(
    "get_general_data",
    "general_analysis"
)
agent.add_edge(
    "general_analysis",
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