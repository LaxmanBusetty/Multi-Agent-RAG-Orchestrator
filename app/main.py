from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.graph import graph
from app.state import AgentState
from app.rag.index import get_index

app = FastAPI(title="Multi-Agent RAG Orchestrator")

class QueryRequest(BaseModel):
    query: str

@app.on_event("startup")
async def startup_event():
    # Ensure index exists on startup
    get_index()

@app.post("/run")
async def run_workflow(request: QueryRequest):
    """
    Executes the multi-agent workflow for the given query.
    """
    initial_state: AgentState = {
        "user_query": request.query,
        "plan": [],
        "needs_retrieval": False,
        "retrieved_docs": [],
        "execution_result": "",
        "validation_result": "",
        "final_answer": "",
        "citations": [],
        "messages": []
    }
    
    try:
        # Run the graph
        final_state = graph.invoke(initial_state)
        return final_state
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
