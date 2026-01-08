from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from app.state import AgentState

class ValidationResult(BaseModel):
    is_valid: bool = Field(description="Whether the answer is valid and supported by context.")
    reason: str = Field(description="Reason for approval or rejection.")

llm = ChatOpenAI(model="gpt-4o", temperature=0)
parser = PydanticOutputParser(pydantic_object=ValidationResult)

system_template = """You are a strict Validator Agent. Your job is to verify the execution result against the retrieved context.

Check for:
1. Hallucinations: Does the answer contain facts not present in the context?
2. Missing Citations: Are claims made without [x] citations?
3. Incorrect Citations: Do the citations specificy sources that actually contain the information?

If ANY fail, set is_valid to False.
If the answer is "I don't know" or "No documents found", and that is accurate based on the context, then it is Valid.

Context:
{context}

Answer:
{answer}
"""

human_template = "{format_instructions}"

prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("human", human_template)
])

def validator_node(state: AgentState) -> AgentState:
    """
    Validates the generated answer.
    """
    print("--- VALIDATOR AGENT ---")
    execution_result = state["execution_result"]
    retrieved_docs = state.get("retrieved_docs", [])
    
    context_str = ""
    for i, doc in enumerate(retrieved_docs):
        index = i + 1
        context_str += f"Source [{index}]: {doc['content']}\n\n"
        
    chain = prompt | llm | parser
    
    try:
        result: ValidationResult = chain.invoke({
            "context": context_str,
            "answer": execution_result,
            "format_instructions": parser.get_format_instructions()
        })
        
        status = "APPROVE" if result.is_valid else "REJECT"
        final_answer = execution_result if result.is_valid else f"REJECTED: {result.reason} \n\nOriginal Answer: {execution_result}"
        
        return {
            "validation_result": status,
            "final_answer": final_answer
        }
        
    except Exception as e:
        print(f"Validator Error: {e}")
        return {
            "validation_result": "ERROR",
            "final_answer": "Validation failed due to internal error."
        }
