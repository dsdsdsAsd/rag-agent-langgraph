
import chromadb
from langchain_community.document_loaders import CSVLoader, DirectoryLoader, UnstructuredMarkdownLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama.embeddings import OllamaEmbeddings

from configs import settings

def main():
    """
    Main function to clear existing collections and vectorize all data sources.
    """
    print("--- Starting Data Vectorization ---")

    # --- Initialize Connections ---
    embeddings = OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL, 
        base_url=settings.OLLAMA_HOST
    )
    chroma_client = chromadb.HttpClient(
        host=settings.CHROMA_HOST, 
        port=settings.CHROMA_PORT
    )

    print(f"Initialized connections to Ollama ('{settings.EMBEDDING_MODEL}') and ChromaDB.")

    # --- Clear Old Collections (for clean slate) ---
    try:
        chroma_client.delete_collection(name=settings.PRODUCT_COLLECTION_NAME)
        print(f"Successfully deleted old collection: '{settings.PRODUCT_COLLECTION_NAME}'")
    except Exception:
        print(f"Collection '{settings.PRODUCT_COLLECTION_NAME}' did not exist, skipping deletion.")

    try:
        chroma_client.delete_collection(name=settings.GENERAL_KB_COLLECTION_NAME)
        print(f"Successfully deleted old collection: '{settings.GENERAL_KB_COLLECTION_NAME}'")
    except Exception:
        print(f"Collection '{settings.GENERAL_KB_COLLECTION_NAME}' did not exist, skipping deletion.")

    # --- Vectorize Product Catalog ---
    print(f"\nLoading products from {settings.PRODUCTS_CSV_PATH}...")
    csv_loader = CSVLoader(
        file_path=settings.PRODUCTS_CSV_PATH, 
        encoding="utf-8",
        metadata_columns=["name", "price", "in_stock", "description"]
    )
    product_docs = csv_loader.load()

    # Post-process to create a richer page_content
    for doc in product_docs:
        name = doc.metadata.get("name", "")
        description = doc.metadata.get("description", "")
        price = doc.metadata.get("price", "")
        in_stock = "в наличии" if doc.metadata.get("in_stock", "false").lower() == "true" else "нет в наличии"
        
        doc.page_content = (
            f"Название: {name}. "
            f"Описание: {description}. "
            f"Цена: {price} руб. "
            f"Наличие: {in_stock}."
        )
    print(f"Loaded {len(product_docs)} documents from CSV.")

    Chroma.from_documents(
        documents=product_docs,
        embedding=embeddings,
        client=chroma_client,
        collection_name=settings.PRODUCT_COLLECTION_NAME
    )
    print(f"Successfully vectorized and stored products in '{settings.PRODUCT_COLLECTION_NAME}'.")

    # --- Vectorize General Knowledge Base ---
    print(f"\nLoading general knowledge from {settings.GENERAL_KB_PATH}...")
    dir_loader = DirectoryLoader(
        path=settings.GENERAL_KB_PATH,
        glob="**/*.md", # Load only markdown files
        loader_cls=UnstructuredMarkdownLoader,
        show_progress=True,
        use_multithreading=True
    )
    general_docs = dir_loader.load()
    print(f"Loaded {len(general_docs)} documents from directory.")

    Chroma.from_documents(
        documents=general_docs,
        embedding=embeddings,
        client=chroma_client,
        collection_name=settings.GENERAL_KB_COLLECTION_NAME
    )
    print(f"Successfully vectorized and stored general knowledge in '{settings.GENERAL_KB_COLLECTION_NAME}'.")

    # --- Verification ---
    product_count = chroma_client.get_collection(name=settings.PRODUCT_COLLECTION_NAME).count()
    general_count = chroma_client.get_collection(name=settings.GENERAL_KB_COLLECTION_NAME).count()
    print("\n--- Verification ---")
    print(f"Documents in '{settings.PRODUCT_COLLECTION_NAME}': {product_count}")
    print(f"Documents in '{settings.GENERAL_KB_COLLECTION_NAME}': {general_count}")
    print("--- Data Vectorization Complete ---")

if __name__ == "__main__":
    main()
