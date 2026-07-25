import os
import torch
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class ProjectConfig:
    # --- Paths ---
    PDF_PATH = "./Capria-Annual-Report-2024-V3-1.pdf"
    CHROMA_DB_DIR = "./chroma_db_storage"
    
    # --- Embedding Model Config (BGE-m3) ---
    EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
    EMBEDDING_DEVICE = (
        "cuda" if torch.cuda.is_available() 
        else "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        else "cpu"
    )
    ENCODE_KWARGS = {"normalize_embeddings": True}  # Essential for BGE-M3 Cosine similarity
    
    # --- VLM / Generation Model Config (Kimi-k2p6 via Fireworks API) ---
    QWEN_MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "accounts/fireworks/models/kimi-k2p6")
    
    # --- Groq Models ---
    GROQ_REFINE_MODEL = os.environ.get("GROQ_REFINE_MODEL", "llama-3.1-8b-instant")
    GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    
    # --- Chunking & Extraction Profiles ---
    CHUNK_SIZE = 900
    CHUNK_OVERLAP = 150
    RETRIEVAL_K = 9

    @classmethod
    def validate_environment(cls):
        """Ensures all necessary structures exist before starting execution."""
        os.makedirs(cls.CHROMA_DB_DIR, exist_ok=True)
        print(f"[INFO] Initializing system: Embeddings Compute -> {cls.EMBEDDING_DEVICE}")