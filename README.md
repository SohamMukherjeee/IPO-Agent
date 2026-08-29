# IPO Agent

## 27:08:2026

1. Dummy Data
2. Tool Calling
3. Conditional Edge

Feature : Basic get the details of dummy data

                 call_llm
                    │
                    ↓
              should_continue
                 /       \
              tool       END
               ↓
         invoke_tools
               ↓
           call_llm
               ↓
          should_continue
               ↓
              END

## 28:08:2026

1. Added GMP Tool
2. Added Financial Analysis Tool
3. Basically learnd how to use multiple tools in a single agent and how to use conditional edges to call the tools based on the user input. Example ,
   `get_ipo_details()`
   `get_gmp()`
   `get_subscription_details()`
   `get_financial_details()`

Feature : Get the details of dummy data and also get the GMP of the company and also get the financial analysis of the company.

                 call_llm
                    │
                    ↓
              should_continue
                /        \
               /          \
             tool          END
               │
               ↓
        ┌──────────────────────┐
        │   Tool calls         │
        │                      │
        │  get_gmp             │
        │  get_subscription    │
        │  get_financial_details│
        └───────────┬──────────┘
                    ↓
                call_llm
                    ↓
              should_continue
                    ↓
                    END

## 29:08:2026

1. Added System Prompt to the agent to make it more robust and to make it more user friendly.
2. Improved the agent's ability to handle complex queries and provide more accurate and relevant information.
3. Added Memory Saver to the agent to remember the previous conversations and provide more context to the user.
