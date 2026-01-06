"""Settings configuration for MongoDB RAG Agent."""

from pydantic_settings import BaseSettings
from pydantic import Field, ConfigDict
from dotenv import load_dotenv
from typing import Optional

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = ConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    # MongoDB Configuration
    mongodb_uri: str = Field(..., description="MongoDB Atlas connection string")

    mongodb_database: str = Field(default="rag_db", description="MongoDB database name")

    mongodb_collection_documents: str = Field(
        default="documents", description="Collection for source documents"
    )

    mongodb_collection_chunks: str = Field(
        default="chunks", description="Collection for document chunks with embeddings"
    )

    mongodb_vector_index: str = Field(
        default="vector_index",
        description="Vector search index name (must be created in Atlas UI)",
    )

    mongodb_text_index: str = Field(
        default="text_index",
        description="Full-text search index name (must be created in Atlas UI)",
    )

    # LLM Configuration (supports OpenAI-compatible and Azure OpenAI)
    llm_provider: str = Field(
        default="azure",
        description="LLM provider (openai, azure, openrouter, ollama, etc.)",
    )

    llm_api_key: Optional[str] = Field(
        default=None, description="API key for the LLM provider (non-Azure)"
    )

    llm_model: str = Field(
        default="gpt-4o",
        description="Model to use for search and summarization",
    )

    llm_base_url: Optional[str] = Field(
        default=None,
        description="Base URL for the LLM API (for OpenAI-compatible providers)",
    )

    # Azure OpenAI Configuration
    azure_openai_endpoint: Optional[str] = Field(
        default=None, description="Azure OpenAI endpoint URL"
    )

    azure_openai_api_key: Optional[str] = Field(
        default=None, description="Azure OpenAI API key"
    )

    azure_openai_deployment: str = Field(
        default="gpt-4o", description="Azure OpenAI deployment name for LLM"
    )

    azure_openai_api_version: str = Field(
        default="2025-01-01-preview", description="Azure OpenAI API version"
    )

    azure_openai_embedding_endpoint: Optional[str] = Field(
        default=None, description="Azure OpenAI embedding endpoint URL"
    )

    azure_openai_embedding_deployment: str = Field(
        default="text-embedding-ada-002",
        description="Azure OpenAI deployment name for embeddings",
    )

    # Embedding Configuration (non-Azure)
    embedding_provider: str = Field(
        default="azure", description="Embedding provider (openai, azure)"
    )

    embedding_api_key: Optional[str] = Field(
        default=None, description="API key for embedding provider (non-Azure)"
    )

    embedding_model: str = Field(
        default="text-embedding-ada-002", description="Embedding model to use"
    )

    embedding_base_url: Optional[str] = Field(
        default=None, description="Base URL for embedding API (non-Azure)"
    )

    embedding_dimension: int = Field(
        default=1536,
        description="Embedding vector dimension (1536 for ada-002 and text-embedding-3-small)",
    )

    # Search Configuration
    default_match_count: int = Field(
        default=10, description="Default number of search results to return"
    )

    max_match_count: int = Field(
        default=50, description="Maximum number of search results allowed"
    )

    default_text_weight: float = Field(
        default=0.3, description="Default text weight for hybrid search (0-1)"
    )


def load_settings() -> Settings:
    """Load settings with proper error handling."""
    try:
        return Settings()
    except Exception as e:
        error_msg = f"Failed to load settings: {e}"
        if "mongodb_uri" in str(e).lower():
            error_msg += "\nMake sure to set MONGODB_URI in your .env file"
        if "llm_api_key" in str(e).lower():
            error_msg += "\nMake sure to set LLM_API_KEY in your .env file"
        if "embedding_api_key" in str(e).lower():
            error_msg += "\nMake sure to set EMBEDDING_API_KEY in your .env file"
        raise ValueError(error_msg) from e
