"""Step 2 of RAG: load the saved FAISS index and search it."""
from functools import lru_cache
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import config


@lru_cache(maxsize=1)
def get_store():
    if not (config.INDEX_DIR / "index.faiss").exists():   # fresh clone: build it once
        import build_index
        build_index.main()
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return FAISS.load_local(
        str(config.INDEX_DIR), embeddings, allow_dangerous_deserialization=True  # our own index
    )


def search(query: str, k: int = config.TOP_K):
    """Return the k most similar chunks as (source file, text, distance)."""
    results = get_store().similarity_search_with_score(query, k=k)
    return [(Path(d.metadata["source"]).name, d.page_content, float(s)) for d, s in results]
