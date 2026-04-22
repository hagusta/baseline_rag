import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import chainlit as cl
from langchain_core.documents import Document

from app.config import get_config
from app.llm import get_llm
from app.retriever import get_retriever


SYSTEM_PROMPT = """You are a helpful AI assistant. Use the provided context to answer the user's question.

Context:
{context}

Answer the question based on the context above. If the context doesn't contain enough information to answer the question, say so."""


@cl.on_chat_start
async def main():
    config = get_config()
    retriever = get_retriever()
    llm = get_llm()

    await cl.Message(
        content="Welcome to Baseline RAG! Ask me anything based on the loaded documents."
    ).send()


@cl.on_message
async def main(message: cl.Message):
    config = get_config()
    retriever = get_retriever()
    llm = get_llm()

    query = message.content

    docs = retriever.search(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    try:
        prompt = f"""Context:
{context}

Question: {query}

Answer:"""

        answer = llm.complete(prompt)
    except Exception as e:
        answer = f"(LLM unavailable: {e})"

    sources_text = "\n".join([
        f"- [{doc.metadata.get('score', 0):.3f}] {doc.page_content[:100]}..."
        for doc in docs
    ])

    await cl.Message(
        content=f"**Answer:**\n{answer}\n\n**Sources:**\n{sources_text}"
    ).send()


if __name__ == "__main__":
    import os

    os.environ.setdefault("CHAINLIT_CONFIG", "config.yaml")
    cl.run()