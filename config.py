import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# ============================================================
# GOOGLE GEMINI
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_CHAT_MODEL = os.getenv(
    "GEMINI_CHAT_MODEL",
    "gemini-3.5-flash"
)

GEMINI_EMBED_MODEL = os.getenv(
    "GEMINI_EMBED_MODEL",
    "gemini-embedding-001"
)

# ============================================================
# RAG
# ============================================================

DOCS_FOLDER = str(BASE_DIR / "knowledge_base")
INDEX_FILE = str(BASE_DIR / "vector_store.pkl")

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 4

# ============================================================
# CHAT DATABASE
# ============================================================

DB_FILE = str(BASE_DIR / "chat_history.db")

# ============================================================
# SECURITY
# ============================================================

MAX_UPLOAD_MB = 15
MAX_QUERY_CHARS = 4000
MAX_CONTEXT_CHARS = 16000
MAX_HISTORY_MESSAGES = 8

ALLOWED_EXTENSIONS = {
    ".txt",
    ".md",
    ".pdf",
}

# ============================================================
# EVALUATION
# ============================================================

EVAL_DATASET = str(BASE_DIR / "eval_dataset.json")