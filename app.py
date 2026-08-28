from langchain_core.messages import HumanMessage
from agent import graph


def main():

    while True:

        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        result = graph.invoke({
            "messages": [
                HumanMessage(content=user_input)
            ]
        })

        print("\nAssistant:")
        print(result["messages"][-1].content)


if __name__ == "__main__":
    main()