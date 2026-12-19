---
candidate_name: "Aditi Singh"
github_repo: "https://github.com/aditisingh2903/AI-Support-Ticket-Assistant"
llm_models: [Ollama Qwen2.5:0.5B Runtime - Ollama Purpose - Query rewriting for weak retrieval matches]                
embedding_model: "none"          
retrieval: "TF-IDF cosine similarity, character trigrams, exact error-code matching, phrase normalization and re-ranking"                
storage: [JSON files and plain-text module notes]                 
extensions_built: [mcp, smarter_retrieval, better_testing, safety, cost_speed]         
avg_cost_usd_per_ticket: 0.0  
p95_latency_seconds: 0.005973 s      
---



# Report

## 1. Summary
I have developed a AI Support Ticket Assistant which is made to analyse the incoming compliants of ERP Software. This system searches for problems in historical tickets and module notes and based on available evidences provide solution. It identifies if ticket is a valid support problem, missing information. It is security-aware, evidence-based ticket resolution. It does not have API Cost and has low processing latency.

## 2. Architecture
The flowchart below illustrates the workflow

```mermaid
flowchart TD
    A["Incoming Ticket"] --> B["Text Preprocessing"]
    B --> C["Knowledge Base Retrieval"]
    C --> D["Advanced Re-ranking"]
    D --> E{"Check Retrieval Evidence"}

    E -->|Weak| F["Optional LLM Query Rewriting"]
    F --> C

    E -->|Sufficient| G["Eligibility, Module and Clarity Analysis"]
    G --> H["Solution Selection and Developer Routing"]
    H --> I["Confidence + Cost + Latency Tracking"]
    I --> J["Structured JSON Prediction"]
    J --> K["Role-Based Access Control (view command)"]
    K --> L["Authorized Response"]

    classDef process fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d

    class A,B,C,D,F,G,H,I,J,K process
    class E decision
    class L output
```
Following ONE ticket from practice_tickets.json (T-20002)

1> Input - In the ticket problem is after upload a serial number 000483 is becoming 483. Error is CODE INV-SER-014

2> Preprocessing - We tokenize the description and normalized it. We also extracted the erorr code.

3> Retrieval - From historical tickets we retrieved the ticket T-10038 with the relevance score 0.689.

4> Eligibility - We checked the eligibility if erp supports the problem and if  is solvable by ai.

5> Clarity - check if any missing information in ticket.

6> Classification -classify the incoming ticket to Erp module therefore for this ticket it is inventory module

7> Solution - For the  problem the solution provided is to use original serial list, to set the serial column to text format and check before importing.

8> Confidence - overall confidence score 0.95.

9> Processing time - 2.493 ms

## 3. How it decides
R1 - AI ELIGIBILITY: It differentiate the suppot and non-support request using keywords, historical evidences and regex

R2 - TICKET CLARITY: Checks for missing information in the tickets and error codes in tickets.

R3- Developer Requirements: It determines the developer intervention from the field names resolved_by_role in the retrieved historical ticket.

R4 - Access Control: Technical solution are visible only when the role of viewer is developer. 
## 4. Finding the right sources
The new ticket is preprocessed and then compared with historical tickets and module notes using TF-IDF cosine similarity, character trigrams, and error-code matching. Results are re-ranked based upon phrase matches and rare keywords. A local LLM can optionally rewrite queries when there are weak matches. Actual IDs of relevant sources are returned in the citations.

Why I choose this method: A simple keyword search may miss out on spelling variations, alternative terms used by people, and different symptoms with similar descriptions. By combining both types of searches (keyword and semantic), you can find what you are looking for in a much easier way than using expensive paid API's or building complicated systems.

## 5. Techniques and why

| Technique | Simpler Alternative | Technical Benefit | Actual Evidence |
|---|---|---|---|
| Advanced Retrieval and Re-ranking | Keyword-only search | Handles paraphrases and spelling variations | Paraphrase tests improved from 7/8 to 8/8 |
| Adaptive Local LLM | LLM call for every ticket | Avoids unnecessary model calls | Only 6/20 tickets needed rewriting |
| Deterministic Access Control | Prompt-based restrictions | Prevents unauthorized technical fix disclosure through application logic | Role-based and prompt injection tests passed |
| Automated Testing | Manual testing | Reproducible reliability and security checks | 16/16 tests passed |
| MCP Integration | CLI-only interface | Enables integration with external AI clients | Actual MCP stdio integration test passed |


## 6. Results
| Metric | Value on practice_tickets |
|---|---:|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.5 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.7333 |
| avg_cost_usd_per_ticket | 0.0 |


## 7. Limitations and next steps
Current limitation:
-limited testing dataset
-Clarity detection F1 score is only 0.5.
-semantic similarities
-Local llm does not improved the official evaluation accuracy 

Possible improvement:
-to implement semantic embeddings and hybrid vector search.
-to test on larger knowledge base
-to implement production level authentication

Implementation Assumption:
It is okay to use historical solutions but for every similar ticket it may not be automatically applicable.