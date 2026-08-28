# IPO Agent 
### 27:08:2026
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
