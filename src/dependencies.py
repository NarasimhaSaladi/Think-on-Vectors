"""Dependencies for MongoDB RAG Agent.

Supports both OpenAI and Azure OpenAI for embeddings.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Union
import logging
from pymongo import AsyncMongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
import openai
from openai import AsyncAzureOpenAI, AsyncOpenAI
from src.settings import load_settings

logger = logging.getLogger(__name__)


@dataclass
class AgentDependencies:
    """Dependencies injected into the agent context."""

    # Core dependencies
    mongo_client: Optional[AsyncMongoClient] = None
    db: Optional[Any] = None
    openai_client: Optional[Union[AsyncOpenAI, AsyncAzureOpenAI]] = None
    settings: Optional[Any] = None
    is_azure_embedding: bool = False
    embedding_model_name: str = ""

    # Session context
    session_id: Optional[str] = None
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    query_history: list = field(default_factory=list)

    async def initialize(self) -> None:
        """
        Initialize external connections.

        Raises:
            ConnectionFailure: If MongoDB connection fails
            ServerSelectionTimeoutError: If MongoDB server selection times out
            ValueError: If settings cannot be loaded
        """
        if not self.settings:
            self.settings = load_settings()
            logger.info("settings_loaded", database=self.settings.mongodb_database)

        # Initialize MongoDB client
        if not self.mongo_client:
            try:
                self.mongo_client = AsyncMongoClient(
                    self.settings.mongodb_uri, serverSelectionTimeoutMS=5000
                )
                self.db = self.mongo_client[self.settings.mongodb_database]

                # Verify connection with ping
                await self.mongo_client.admin.command("ping")
                logger.info(
                    "mongodb_connected",
                    database=self.settings.mongodb_database,
                    collections={
                        "documents": self.settings.mongodb_collection_documents,
                        "chunks": self.settings.mongodb_collection_chunks,
                    },
                )
            except (ConnectionFailure, ServerSelectionTimeoutError) as e:
                logger.exception("mongodb_connection_failed", error=str(e))
                raise

        # Initialize embedding client (Azure or OpenAI)
        if not self.openai_client:
            if self.settings.embedding_provider.lower() == "azure":
                # Azure OpenAI client for embeddings
                azure_endpoint = self.settings.azure_openai_embedding_endpoint
                if azure_endpoint:
                    parts = azure_endpoint.split("/openai/")
                    base_endpoint = parts[0] if parts else azure_endpoint

                self.openai_client = AsyncAzureOpenAI(
                    azure_endpoint=base_endpoint,
                    api_key=self.settings.azure_openai_api_key,
                    api_version="2023-05-15"
                )
                self.is_azure_embedding = True
                self.embedding_model_name = self.settings.azure_openai_embedding_deployment
                logger.info(
                    "azure_openai_client_initialized",
                    model=self.embedding_model_name,
                    dimension=self.settings.embedding_dimension,
                )
            else:
                # Standard OpenAI client
                self.openai_client = AsyncOpenAI(
                    api_key=self.settings.embedding_api_key,
                    base_url=self.settings.embedding_base_url,
                )
                self.is_azure_embedding = False
                self.embedding_model_name = self.settings.embedding_model
                logger.info(
                    "openai_client_initialized",
                    model=self.embedding_model_name,
                    dimension=self.settings.embedding_dimension,
                )

    async def cleanup(self) -> None:
        """Clean up external connections."""
        if self.mongo_client:
            await self.mongo_client.close()
            self.mongo_client = None
            self.db = None
            logger.info("mongodb_connection_closed")

    async def get_embedding(self, text: str) -> list[float]:
        """
        Generate embedding for text using OpenAI or Azure OpenAI.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats

        Raises:
            Exception: If embedding generation fails
        """
        if not self.openai_client:
            await self.initialize()

        response = await self.openai_client.embeddings.create(
            model=self.embedding_model_name, input=text
        )
        # Return as list of floats - MongoDB stores as native array
        return response.data[0].embedding

    def set_user_preference(self, key: str, value: Any) -> None:
        """
        Set a user preference for the session.

        Args:
            key: Preference key
            value: Preference value
        """
        self.user_preferences[key] = value

    def add_to_history(self, query: str) -> None:
        """
        Add a query to the search history.

        Args:
            query: Search query to add to history
        """
        self.query_history.append(query)
        # Keep only last 10 queries
        if len(self.query_history) > 10:
            self.query_history.pop(0)
