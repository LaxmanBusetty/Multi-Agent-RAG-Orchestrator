from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from app.state import AgentState

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o", temperature=0)

system_template = """You are an Execution Agent. Your task is to answer the user's query based STRICTLY on the provided retrieved context.

RULES:
1. You MUST use the information from the Context provided.
2. You MUST cite your sources using inline citations like [1], [2].
3. The format of the citation should correspond to the index of the source in the "References" list (1-indexed).
4. Matches sources by their content. 
5. If the context does not contain enough information to answer the question, state that clearly. DO NOT hallucinate.
6. Return the final answer.

Context:
{context}

Plan:
{plan}
"""

human_template = "Question: {query}"

prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("human", human_template)
])

def executor_node(state: AgentState) -> AgentState:
    """
    Generates the answer using the retrieved context.
    """
    print("--- EXECUTOR AGENT ---")
    query = state["user_query"]
    plan = state["plan"]
    retrieved_docs = state.get("retrieved_docs", [])
    
    # Format context with IDs for citation
    context_str = ""
    citations_metadata = []
    
    if not retrieved_docs:
        context_str = "No external documents retrieved. Answer based on general knowledge only if appropriate, otherwise state lack of info."
    else:
        for i, doc in enumerate(retrieved_docs):
            index = i + 1
            context_str += f"Source [{index}]: {doc['file_name']} (Chunk ID: {doc['chunk_id']})\nContent: {doc['content']}\n\n"
            citations_metadata.append(f"[{index}] {doc['file_name']}")
            
    chain = prompt | llm
    
    response = chain.invoke({
        "context": context_str,
        "plan": "\n".join(plan),
        "query": query
    })
    
    return {
        "execution_result": response.content,
        "citations": citations_metadata
    }
