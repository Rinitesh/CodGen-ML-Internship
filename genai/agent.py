"""LangChain agent: plans, calls tools (model, RAG, data), remembers the conversation.

Needs Ollama running locally with a tool-calling model:
    ollama pull qwen2.5:7b
Run a quick chat in the terminal:  python genai/agent.py
"""
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

import config
from tools import ALL_TOOLS

SYSTEM_PROMPT = """You are CardioCare Assistant, helping a doctor use a heart disease risk model.
- To predict a patient's risk, call predict_risk.
- For feature meanings, model details or medical background, call search_knowledge and
  cite the source file in square brackets, e.g. [02_model_card.md].
- For questions about the training data, call dataset_stats.
- If the tools do not contain the answer, say you don't know. Never invent numbers.
- Always remind the user that this is a screening aid and a doctor must make the decision."""


def build_agent():
    llm = ChatOllama(model=config.LLM_MODEL, temperature=0)
    return create_agent(model=llm, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT,
                        checkpointer=InMemorySaver())       # conversation memory


def ask(agent, question: str, thread_id: str = "default"):
    """Returns (final answer, list of tool names called)."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]},
                          config={"configurable": {"thread_id": thread_id}})
    msgs = result["messages"]
    tools_used = [tc["name"] for m in msgs for tc in (getattr(m, "tool_calls", None) or [])]
    return msgs[-1].content, tools_used


if __name__ == "__main__":
    agent = build_agent()
    print("Ask CardioCare (type 'exit' to stop)")
    while (q := input("> ").strip()) != "exit":
        answer, used = ask(agent, q, thread_id="cli")
        print(f"{answer}\n  (tools: {used})\n")
