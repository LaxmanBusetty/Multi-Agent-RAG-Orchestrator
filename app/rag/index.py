import os
import shutil
from typing import List
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding

# Constants
DOCUMENTS_DIR = "documents"
STORAGE_DIR = "storage"

# Configure LlamaIndex to use OpenAI embeddings by default
Settings.embedding = OpenAIEmbedding(model="text-embedding-3-small")

def build_index():
    """
    Reads documents from the documents directory, creates a vector index,
    and persists it to storage.
    """
    if not os.path.exists(DOCUMENTS_DIR):
        os.makedirs(DOCUMENTS_DIR)
        return None

    # check if documents dir is empty
    if not os.listdir(DOCUMENTS_DIR):
        print("No documents found in documents directory.")
        return None

    print("Building index from documents...")
    documents = SimpleDirectoryReader(DOCUMENTS_DIR).load_data()
    
    # Create index
    index = VectorStoreIndex.from_documents(documents)
    
    # Persist index
    index.storage_context.persist(persist_dir=STORAGE_DIR)
    print("Index built and persisted to storage.")
    return index

def get_index():
    """
    Loads the index from storage if it exists, otherwise builds it.
    """
    if os.path.exists(STORAGE_DIR) and os.listdir(STORAGE_DIR):
        try:
            storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
            index = load_index_from_storage(storage_context)
            return index
        except Exception as e:
            print(f"Error loading index: {e}. Rebuilding...")
            return build_index()
    else:
        return build_index()

def query_index(query: str, top_k: int = 3) -> List[TextNode]:
    """
    Queries the index and returns the top_k retrieved nodes.
    Returns a list of raw nodes (chunks) with metadata.
    """
    index = get_index()
    if not index:
        return []
    
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)
    
    return [node.node for node in nodes]
