import streamlit as st
import requests
import json

st.set_page_config(page_title="Multi-Agent RAG Orchestrator", layout="wide")

st.title("🤖 Multi-Agent RAG Orchestrator")
st.markdown("### Enterprise-Grade Observability Dashboard")

# Sidebar configuration
with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", "http://localhost:8000/run")
    st.info("Ensure the backend API is running on localhost:8000")

# Main Query Interface
query = st.text_area("Enter your operational question:", height=100)

if st.button("Run Orchestrator", type="primary"):
    if not query:
        st.warning("Please enter a query.")
    else:
        with st.spinner("Orchestrating agents..."):
            try:
                response = requests.post(api_url, json={"query": query})
                if response.status_code == 200:
                    data = response.json()
                    
                    # Layout: 2 Columns for detailed view
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.subheader("1️⃣ Planner Agent")
                        with st.expander("Execution Plan", expanded=True):
                            st.write("**Needs Retrieval:**", data.get("needs_retrieval"))
                            st.write("**Plan Steps:**")
                            for i, step in enumerate(data.get("plan", [])):
                                st.write(f"{i+1}. {step}")
                        
                        st.subheader("2️⃣ Retrieval Agent")
                        if data.get("needs_retrieval"):
                            with st.expander("Retrieved Context", expanded=True):
                                docs = data.get("retrieved_docs", [])
                                if docs:
                                    for i, doc in enumerate(docs):
                                        st.markdown(f"**[{i+1}] {doc['file_name']}** (Chunk ID: {doc['chunk_id']})")
                                        st.caption(doc['content'][:300] + "...")
                                        st.divider()
                                else:
                                    st.write("No documents retrieved.")
                        else:
                            st.info("Skipped (Not needed)")

                    with col2:
                        st.subheader("3️⃣ Execution Agent")
                        with st.expander("Generated Response", expanded=True):
                            st.write(data.get("execution_result"))
                            st.markdown("#### Citations")
                            citations = data.get("citations", [])
                            if citations:
                                for cit in citations:
                                    st.caption(cit)
                            else:
                                st.caption("No citations provided.")
                        
                        st.subheader("4️⃣ Validator Agent")
                        validation = data.get("validation_result")
                        if validation == "APPROVE":
                            st.success(f"DECISION: {validation}")
                        else:
                            st.error(f"DECISION: {validation}")
                    
                    st.divider()
                    st.header("🏁 Final Answer")
                    st.markdown(data.get("final_answer"))
                    
                else:
                    st.error(f"Error ({response.status_code}): {response.text}")
            except Exception as e:
                st.error(f"Connection Error: {e}")
