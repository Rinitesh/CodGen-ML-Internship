"""Step 1 of RAG: load documents, split into chunks, embed them, save a FAISS index.

Run:  python genai/build_index.py
"""
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import config


def main():
    loader = DirectoryLoader(
        str(config.KNOWLEDGE_DIR), glob="**/*.md", loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = [d for d in loader.load() if not d.metadata["source"].endswith("README.md")]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(config.INDEX_DIR))
    print(f"Indexed {len(docs)} documents as {len(chunks)} chunks -> {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
