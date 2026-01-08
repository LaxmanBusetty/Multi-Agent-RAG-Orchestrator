import operator
from typing import Annotated, List, Dict, Optional, Any, TypedDict
from pydantic import BaseModel, Field

class AgentState(TypedDict):
    """
    Represents the shared state of the multi-agent system.
    All agents read and write to this state.
    """
    user_query: str
    plan: List[str]
    needs_retrieval: bool
    retrieved_docs: List[Dict[str, Any]]  # List of chunks with metadata
    execution_result: str
    validation_result: str  # "APPROVE" or "REJECT"
    final_answer: str
    citations: List[str]
    messages: Annotated[List[Any], operator.add] # For LangGraph message history if needed, though we use explicit fields mainly.

class Plan(BaseModel):
    """Structured output from the Planner Agent."""
    steps: List[str] = Field(description="List of steps to execute the task.")
    needs_retrieval: bool = Field(description="Whether external information retrieval is required.")
