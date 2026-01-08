from typing import Literal
from langgraph.graph import StateGraph, END
from app.state import AgentState
from app.agents.planner import planner_node
from app.agents.retriever import retriever_node
from app.agents.executor import executor_node
from app.agents.validator import validator_node

def route_from_planner(state: AgentState) -> Literal["retriever", "executor"]:
    if state["needs_retrieval"]:
        return "retriever"
    else:
        return "executor"

# Define the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retriever_node)
workflow.add_node("executor", executor_node)
workflow.add_node("validator", validator_node)

# Add edges
workflow.set_entry_point("planner")

workflow.add_conditional_edges(
    "planner",
    route_from_planner
)

workflow.add_edge("retriever", "executor")
workflow.add_edge("executor", "validator")
workflow.add_edge("validator", END)

# Compile graph
graph = workflow.compile()
