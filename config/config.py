"""
Configuration management for the face detection application.
Loads settings from environment variables with validation.
"""

import os
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # === LLM Configuration ===
    groq_api_key: str = Field(
        ...,
        description="Groq API key for LLM queries"
    )
    
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model to use for RAG queries"
    )
    
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Temperature for LLM responses (0.0 = deterministic)"
    )
    
    llm_max_tokens: Optional[int] = Field(
        default=None,
        description="Maximum tokens for LLM responses"
    )
    
    # === Embedding Configuration ===
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model (still needed for vector embeddings)"
    )
    
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key for embeddings (optional if using local embeddings)"
    )
    
    # === RAG Configuration ===
    documents_path: Path = Field(
        default=Path("data/documents"),
        description="Path to documents directory"
    )
    
    index_path: Path = Field(
        default=Path("data/document_index"),
        description="Path to vector index storage"
    )
    
    chunk_size: int = Field(
        default=512,
        ge=128,
        le=2048,
        description="Chunk size for document splitting"
    )
    
    chunk_overlap: int = Field(
        default=50,
        ge=0,
        le=512,
        description="Overlap between chunks"
    )
    
    retrieval_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top results to retrieve"
    )
    
    # === Application Configuration ===
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)"
    )
    
    @field_validator("groq_api_key")
    @classmethod
    def validate_groq_api_key(cls, v: str) -> str:
        """Validate that Groq API key is not empty."""
        if not v or v.strip() == "":
            raise ValueError(
                "GROQ_API_KEY is required. Please set it in your .env file or environment variables."
            )
        return v.strip()
    
    @field_validator("documents_path", "index_path")
    @classmethod
    def validate_paths(cls, v: Path) -> Path:
        """Ensure paths are Path objects."""
        if isinstance(v, str):
            return Path(v)
        return v
    
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(
                f"Invalid log level: {v}. Must be one of {valid_levels}"
            )
        return v_upper


# Global settings instance
try:
    settings = Settings()
except Exception as e:
    print(f"❌ Configuration Error: {e}")
    print("\n💡 Please ensure you have:")
    print("   1. Created a .env file (copy from .env.example)")
    print("   2. Set GROQ_API_KEY in your .env file")
    print("   3. Configured other required settings")
    raise


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings


if __name__ == "__main__":
    # Test configuration loading
    print("✅ Configuration loaded successfully!")
    print(f"   Groq Model: {settings.groq_model}")
    print(f"   Documents Path: {settings.documents_path}")
    print(f"   Index Path: {settings.index_path}")
    print(f"   Log Level: {settings.log_level}")
    print(f"   Retrieval Top K: {settings.retrieval_top_k}")
