from langchain_community.vectorstores import Chroma
from langchain_ollama.embeddings import OllamaEmbeddings

from configs import settings

import chromadb

# Initialize Ollama embeddings
embeddings = OllamaEmbeddings(
    model=settings.EMBEDDING_MODEL, 
    base_url=settings.OLLAMA_HOST
)

# Create a ChromaDB client
client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)

# Initialize Chroma vector stores from existing collections
product_vector_store = Chroma(
    collection_name=settings.PRODUCT_COLLECTION_NAME,
    embedding_function=embeddings,
    client=client
)

general_vector_store = Chroma(
    collection_name=settings.GENERAL_KB_COLLECTION_NAME,
    embedding_function=embeddings,
    client=client
)

# Expose retrievers for the graph to use
product_retriever = product_vector_store.as_retriever(search_kwargs={"k": 5})
general_retriever = general_vector_store.as_retriever(search_kwargs={"k": 3})

print("Retriever tools initialized successfully.")
