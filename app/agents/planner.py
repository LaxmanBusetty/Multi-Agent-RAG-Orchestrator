from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from app.state import AgentState, Plan

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Define the output parser
parser = PydanticOutputParser(pydantic_object=Plan)

# Define the prompt
system_template = """You are a Planner Agent responsible for analyzing user queries and creating a structured execution plan.
Your goal is to determine the steps needed to answer the user's question and strictly decide if external information retrieval is required.

INTERNAL KNOWLEDGE IS FORBIDDEN. If the query requires specific facts, data, or policies not known to a general AI (e.g., company policies, specific codes), you MUST set 'needs_retrieval' to True.

If the user asks a general casual greeting like "hello", retrieval is NOT needed.
If the user asks "What is the detailed company policy on X?", retrieval IS needed.

Structure your output according to the schema.
"""

human_template = "{query}\n\n{format_instructions}"

prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("human", human_template)
])

def planner_node(state: AgentState) -> AgentState:
    """
    Analyzes the user query and generates a plan.
    """
    print("--- PLANNER AGENT ---")
    query = state["user_query"]
    
    chain = prompt | llm | parser
    
    try:
        plan: Plan = chain.invoke({
            "query": query,
            "format_instructions": parser.get_format_instructions()
        })
        
        return {
            "plan": plan.steps,
            "needs_retrieval": plan.needs_retrieval
        }
    except Exception as e:
        print(f"Planner Error: {e}")
        # Fallback in case of parsing error, usually shouldn't happen with gpt-4o and strict schema
        return {
            "plan": ["Error in planning"],
            "needs_retrieval": False
        }
