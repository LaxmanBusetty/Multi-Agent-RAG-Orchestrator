# Multi-Agent RAG Orchestrator

## 1. Project Overview
The **Multi-Agent RAG Orchestrator** is a production-ready system designed to answer operational questions using internal documents. Unlike simple RAG pipelines, this system employs an explicit multi-agent architecture to ensure deterministic orchestration, retrieval-grounded generation, and strict output validation. It is built for enterprise environments where auditability and correctness are paramount.

## 2. Problem Statement
Traditional RAG systems often suffer from:
- **Hallucinations**: Generative models inventing facts not present in the source text.
- **Lack of Transparency**: "Black box" reasoning where it is unclear why a specific answer was generated.
- **Unverified Outputs**: No mechanism to critique or reject poor-quality answers before they reach the user.

This system solves these issues by decomposing the generation process into specialized agent roles with explicit gates and validation steps.

## 3. Architecture
The system utilizes **LangGraph** for orchestration, enforcing a strict state machine:

### Agents
1.  **Planner Agent**: Analyzes the user query and produces a structured execution plan. Crucially, it decides *determinstically* if retrieval is required.
    - *Input*: User Query
    - *Output*: Plan Steps, Needs Retrieval (Bool)
2.  **Retrieval Agent**: Interfaces with the LlamaIndex vector store to fetch relevant document chunks. It adds metadata (chunk ID, filename) to the shared state.
    - *Input*: Query
    - *Output*: List of Document Chunks with Metadata
3.  **Execution Agent**: Generates the answer using *only* the retrieved context and the plan. It is instructed to use inline citations (e.g., `[1]`) that map back to specific retrieved chunks.
    - *Input*: Query, Plan, Retrieved Context
    - *Output*: Draft Answer, Citation list
4.  **Validator Agent**: The final quality gate. It critiques the Execution Agent's output for hallucinations and missing citations. If it detects unsupported claims, it **REJECTS** the answer.
    - *Input*: draft Answer, Original Context
    - *Output*: APPROVE/REJECT, Reason

### Orchestration Flow
```mermaid
graph TD
    Start --> Planner
    Planner -- Needs Retrieval --> Retriever
    Planner -- No Retrieval --> Executor
    Retriever --> Executor
    Executor --> Validator
    Validator --> End
```

## 4. Tech Stack
-   **LangGraph**: For stateful, graph-based agent orchestration.
-   **LangChain**: For LLM chaining and prompt management.
-   **LlamaIndex**: For robust document indexing and retrieval.
-   **FastAPI**: For the RESTful backend API.
-   **Streamlit**: For the observability and debugging UI.
-   **FAISS**: Local vector storage.
-   **Pydantic**: For strict data validation and schema definition.

## 5. Folder Structure
```
multi-agent-rag-orchestrator/
│
├── app/
│   ├── main.py                # FastAPI entry point
│   ├── graph.py               # LangGraph workflow definition
│   ├── state.py               # Shared state schema (TypedDict)
│   ├── agents/                # Agent implementations
│   │   ├── planner.py
│   │   ├── retriever.py
│   │   ├── executor.py
│   │   └── validator.py
│   ├── rag/
│   │   └── index.py           # Indexing logic (LlamaIndex)
│   └── tools/                 # Tool definitions
│
├── streamlit_app.py           # Observability Dashboard
├── documents/                 # Source documents for RAG
├── storage/                   # Persisted FAISS index
├── requirements.txt           # Python dependencies
└── .env.example               # Environment variable template
```

## 6. Setup Instructions

### Prerequisites
-   Python 3.10+
-   OpenAI API Key (GPT-4o recommended for best adherence to complex instructions)

### Installation
1.  **Clone the repository**:
    ```bash
    git clone <repository_url>
    cd multi-agent-rag-orchestrator
    ```

2.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure Environment**:
    Copy `.env.example` to `.env` and add your API key.
    ```bash
    cp .env.example .env
    # Edit .env and paste your OPENAI_API_KEY
    ```

### Running the System

1.  **Add Documents**:
    Place your PDF or Markdown files in the `documents/` directory. A sample policy is provided.

2.  **Start the Backend (API)**:
    ```bash
    uvicorn app.main:app --reload
    ```
    *Note: On the first run, the system will automatically index the documents in the `documents/` folder.*

3.  **Start the Frontend (UI)**:
    Open a new terminal window and run:
    ```bash
    streamlit run streamlit_app.py
    ```

## 7. Example Queries
-   "What are the core working hours?" (Requires Retrieval)
-   "How much is the home office stipend?" (Requires Retrieval)
-   "Hello, how are you?" (No Retrieval needed)


