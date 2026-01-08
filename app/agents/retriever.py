from typing import Any, Dict
from app.state import AgentState
from app.rag.index import query_index

def retriever_node(state: AgentState) -> AgentState:
    """
    Retrieves relevant documents based on the user query.
    """
    print("--- RETRIEVER AGENT ---")
    query = state["user_query"]
    
    # Retrieve docs
    # We retrieve the top 3 chunks
    nodes = query_index(query, top_k=3)
    
    retrieved_docs = []
    for node in nodes:
        retrieved_docs.append({
            "content": node.text,
            "file_name": node.metadata.get("file_name", "unknown"),
            "chunk_id": node.node_id
        })
        
    print(f"Retrieved {len(retrieved_docs)} documents.")
    
    return {
        "retrieved_docs": retrieved_docs
    }
