"""
Query engine module for RAG-based question answering.
Uses Groq LLM for generating responses based on retrieved context.
"""

from typing import Optional

from llama_index.core import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.base.response.schema import Response
from llama_index.llms.groq import Groq
from loguru import logger

from config.config import settings
from rag.retriever import get_retriever, RetrieverError


class QueryEngineError(Exception):
    """Raised when query engine operations fail."""
    pass


def build_query_engine() -> RetrieverQueryEngine:
    """
    Build query engine with custom prompt and Groq LLM.
    
    Returns:
        Configured query engine
        
    Raises:
        QueryEngineError: If query engine building fails
    """
    try:
        logger.info("Building query engine with Groq LLM...")
        
        # Custom prompt for airport security context
        qa_prompt = PromptTemplate(
            """You are an airport security assistant.
Use ONLY the provided context to answer.

Context:
{context_str}

Question:
{query_str}

Answer with:
- decision (ALLOW/DENY/REVIEW)
- short explanation
- policy reference (if any)

If the context doesn't contain enough information, say so clearly.
"""
        )
        
        # Get retriever
        try:
            retriever = get_retriever(top_k=settings.retrieval_top_k)
        except RetrieverError as e:
            raise QueryEngineError(f"Failed to create retriever: {e}") from e
        
        # Initialize Groq LLM
        try:
            from llama_index.core import Settings as LlamaSettings
            
            llm = Groq(
                model=settings.groq_model,
                api_key=settings.groq_api_key,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
            
            # Set LLM globally for LlamaIndex
            LlamaSettings.llm = llm
            
            logger.debug(f"Using Groq model: {settings.groq_model}")
        except Exception as e:
            error_msg = (
                f"Failed to initialize Groq LLM: {str(e)}\n"
                f"Please check your GROQ_API_KEY in .env file"
            )
            logger.error(error_msg)
            raise QueryEngineError(error_msg) from e
        
        
        # Build query engine using index's as_query_engine method
        try:
            # Get the index from retriever
            index = retriever._index
            
            query_engine = index.as_query_engine(
                similarity_top_k=settings.retrieval_top_k,
                text_qa_template=qa_prompt,
            )
        except Exception as e:
            error_msg = f"Failed to build query engine: {str(e)}"
            logger.error(error_msg)
            raise QueryEngineError(error_msg) from e
        
        logger.success("✅ Query engine built successfully")
        
        return query_engine
        
    except QueryEngineError:
        # Re-raise QueryEngineError as-is
        raise
    except Exception as e:
        error_msg = f"Unexpected error building query engine: {str(e)}"
        logger.error(error_msg)
        raise QueryEngineError(error_msg) from e


def query(question: str, engine: Optional[RetrieverQueryEngine] = None) -> str:
    """
    Query the RAG system with a question.
    
    Args:
        question: Question to ask
        engine: Optional pre-built query engine (builds new one if not provided)
        
    Returns:
        Response string
        
    Raises:
        QueryEngineError: If query fails
    """
    if not question or not question.strip():
        raise QueryEngineError("Question cannot be empty")
    
    try:
        # Build engine if not provided
        if engine is None:
            engine = build_query_engine()
        
        logger.info(f"Querying: {question[:100]}...")
        
        # Execute query
        response: Response = engine.query(question)
        
        logger.success("✅ Query completed successfully")
        
        return str(response)
        
    except QueryEngineError:
        # Re-raise QueryEngineError as-is
        raise
    except Exception as e:
        error_msg = f"Query failed: {str(e)}"
        logger.error(error_msg)
        raise QueryEngineError(error_msg) from e


if __name__ == "__main__":
    try:
        engine = build_query_engine()
        
        test_question = (
            "Is a passenger with standard access allowed at Gate B?"
        )
        
        response = query(test_question, engine)
        
        print("\n" + "="*60)
        print("QUESTION:")
        print(test_question)
        print("\n" + "="*60)
        print("RESPONSE:")
        print(response)
        print("="*60 + "\n")
        
    except QueryEngineError as e:
        print(f"❌ Error: {e}")
        exit(1)

