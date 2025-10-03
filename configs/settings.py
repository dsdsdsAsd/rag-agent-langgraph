import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Telegram ---
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# --- Ollama ---
OLLAMA_HOST = "http://localhost:11434"
LLM_MODEL = "llama3.1:latest"

# --- ChromaDB ---
CHROMA_HOST = "localhost"
CHROMA_PORT = 8000

# --- Embedding Model ---
EMBEDDING_MODEL = "nomic-embed-text"

# --- Data Paths ---
PRODUCTS_CSV_PATH = "data/products_rows.csv"
GENERAL_KB_PATH = "data"

# --- Collection Names ---
PRODUCT_COLLECTION_NAME = "products_v2"
GENERAL_KB_COLLECTION_NAME = "general_kb_v2"
