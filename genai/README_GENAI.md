# CardioCare GenAI layer: RAG + AI agent

Adds two things on top of the trained heart disease model:

1. **RAG pipeline**: project documents -> chunks -> embeddings (all-MiniLM-L6-v2) -> FAISS vector database -> semantic search.
2. **AI agent (LangChain)**: an LLM (Ollama, runs locally) that plans, calls tools and remembers the conversation.
   - `predict_risk`: calls the trained scikit-learn pipeline
   - `search_knowledge`: RAG search with source citations
   - `dataset_stats`: statistics from the training data

```
genai/
  config.py          settings (models, paths, chunk size, top-k)
  build_index.py     build the FAISS index from genai/knowledge/
  retriever.py       semantic search over the index
  tools.py           the three agent tools
  agent.py           LangChain agent with memory (terminal chat)
  evaluate.py        retrieval hit@k and tool-selection accuracy
  eval/questions.jsonl   20 labelled test questions
  knowledge/         5 documents: feature dictionary, model card, WHO CVD facts,
                     BP/cholesterol ranges, exercise stress test markers
pages/2_Ask_CardioCare.py   chat page in the Streamlit app
```

## Run it (on your own PC)
```bash
pip install -r genai/requirements-genai.txt
# install Ollama from https://ollama.com, then:
ollama pull qwen2.5:7b
python genai/build_index.py        # build the vector database
python genai/evaluate.py           # retrieval hit@3 (no LLM needed)
python genai/evaluate.py --agent   # + tool-selection accuracy (needs Ollama)
streamlit run app.py               # "Ask CardioCare" appears as a second page
```

Screening aid for learning only. Not a medical device.
