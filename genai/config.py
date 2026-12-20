"""Shared settings for the CardioCare GenAI layer."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # repo root
KNOWLEDGE_DIR = ROOT / "genai" / "knowledge"
INDEX_DIR = ROOT / "genai" / "faiss_index"
PIPELINE_PATH = ROOT / "heart_disease_pipeline.pkl"
DATA_PATH = ROOT / "heart_disease.csv"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # small, runs on CPU
LLM_MODEL = "qwen2.5:7b"        # any Ollama model that supports tool calling
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3
