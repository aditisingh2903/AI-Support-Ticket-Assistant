"""Optional MCP interface. Never exposes privileged technical fixes."""
from mcp.server.fastmcp import FastMCP
from .assistant import Assistant,view
from .retrieval import MODULES

mcp=FastMCP("erp-support")
assistant=Assistant(llm_mode="offline")

@mcp.tool()
def analyse_ticket(subject: str, description: str, attachments_text: str = "", module_hint: str = "") -> dict:
    """Analyse incoming ticket text as a client. No developer privileges are exposed."""
    pred=assistant.predict({"ticket_id":"T-999999","subject":subject,"description":description,
                            "attachments_text":attachments_text,"module":module_hint if module_hint in MODULES else None})
    return view(pred,"client")

@mcp.tool()
def search_knowledge(query: str, limit: int = 5) -> list[dict]:
    """Search knowledge-base sources by ID, module, relevance; no private repair content."""
    seen=set(); result=[]
    for score,doc,_ in assistant.retriever.search(query):
        if score < .15 or doc.id in seen: continue
        seen.add(doc.id)
        result.append({"source_id":doc.id,"source_type":doc.kind,"module":doc.module,
                       "relevance":round(score,4),"technical_review":doc.role=="developer"})
        if len(result)>=max(1,min(limit,10)): break
    return result

if __name__=="__main__":
    mcp.run(transport="stdio")
