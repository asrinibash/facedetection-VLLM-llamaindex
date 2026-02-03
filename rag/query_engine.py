from llama_index.core import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.openai import OpenAI
from rag.retriever import get_retriever


def build_query_engine():
    """
    Build query engine with custom prompt.
    """

    qa_prompt = PromptTemplate(
        """You are an airport security assistant.
Use ONLY the provided context to answer.

Context:
{context_str}

Question:
{query_str}

Answer with:
- decision
- short explanation
- policy reference (if any)
"""
    )

    retriever = get_retriever(top_k=5)

    llm = OpenAI(
        model="gpt-4o-mini",
        temperature=0.0
    )

    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        llm=llm,
        text_qa_template=qa_prompt,
    )

    return query_engine


if __name__ == "__main__":
    engine = build_query_engine()
    response = engine.query(
        "Is a passenger with standard access allowed at Gate B?"
    )
    print(response)
