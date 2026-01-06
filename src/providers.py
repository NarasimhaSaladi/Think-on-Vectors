"""Model providers for Semantic Search Agent.

Supports both OpenAI-compatible providers and Azure OpenAI.
"""

from typing import Optional
from openai import AsyncOpenAI, AsyncAzureOpenAI
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.models.openai import OpenAIChatModel
from src.settings import load_settings


def get_llm_model(model_choice: Optional[str] = None) -> OpenAIChatModel:
    """
    Get LLM model configuration based on environment variables.
    Supports OpenAI-compatible APIs and Azure OpenAI.

    Args:
        model_choice: Optional override for model choice

    Returns:
        Configured LLM model (OpenAIChatModel)
    """
    settings = load_settings()

    # Check if using Azure OpenAI
    if settings.llm_provider.lower() == "azure":
        # Clean the endpoint URL
        azure_endpoint = settings.azure_openai_endpoint
        if azure_endpoint:
            # Extract base URL if full deployment path was provided
            if "/openai/deployments/" in azure_endpoint:
                azure_endpoint = azure_endpoint.split("/openai/deployments/")[0]
            elif "/openai/" in azure_endpoint:
                azure_endpoint = azure_endpoint.split("/openai/")[0]

        # Create AsyncAzureOpenAI client
        client = AsyncAzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_version=settings.azure_openai_api_version,
            api_key=settings.azure_openai_api_key,
        )

        # Use OpenAIChatModel with the Azure client via OpenAIProvider
        model = OpenAIChatModel(
            settings.azure_openai_deployment,
            provider=OpenAIProvider(openai_client=client),
        )
        return model

    # Standard OpenAI-compatible provider
    llm_choice = model_choice or settings.llm_model

    if settings.llm_base_url:
        # Custom OpenAI-compatible endpoint
        client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )
        provider = OpenAIProvider(openai_client=client)
    else:
        # Standard OpenAI
        provider = OpenAIProvider(api_key=settings.llm_api_key)

    return OpenAIChatModel(llm_choice, provider=provider)


def get_embedding_model() -> OpenAIChatModel:
    """
    Get embedding model configuration.
    Uses OpenAI embeddings API, Azure OpenAI, or compatible provider.

    Returns:
        Configured embedding model
    """
    settings = load_settings()

    if settings.embedding_provider.lower() == "azure":
        # Clean the endpoint URL
        azure_endpoint = settings.azure_openai_embedding_endpoint
        if azure_endpoint:
            if "/openai/deployments/" in azure_endpoint:
                azure_endpoint = azure_endpoint.split("/openai/deployments/")[0]
            elif "/openai/" in azure_endpoint:
                azure_endpoint = azure_endpoint.split("/openai/")[0]

        client = AsyncAzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_version="2023-05-15",
            api_key=settings.azure_openai_api_key,
        )
        return OpenAIChatModel(
            settings.azure_openai_embedding_deployment,
            provider=OpenAIProvider(openai_client=client),
        )

    # Standard OpenAI provider for embeddings
    if settings.embedding_base_url:
        client = AsyncOpenAI(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
        )
        provider = OpenAIProvider(openai_client=client)
    else:
        provider = OpenAIProvider(api_key=settings.embedding_api_key)
    
    return OpenAIChatModel(settings.embedding_model, provider=provider)


def get_model_info() -> dict:
    """
    Get information about current model configuration.

    Returns:
        Dictionary with model configuration info
    """
    settings = load_settings()

    if settings.llm_provider.lower() == "azure":
        return {
            "llm_provider": "azure",
            "llm_model": settings.azure_openai_deployment,
            "llm_endpoint": settings.azure_openai_endpoint,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.azure_openai_embedding_deployment
            if settings.embedding_provider.lower() == "azure"
            else settings.embedding_model,
        }

    return {
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_base_url": settings.llm_base_url,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
    }


def validate_llm_configuration() -> bool:
    """
    Validate that LLM configuration is properly set.

    Returns:
        True if configuration is valid
    """
    try:
        settings = load_settings()

        if settings.llm_provider.lower() == "azure":
            # Check Azure-specific requirements
            if not settings.azure_openai_endpoint:
                print("Azure OpenAI endpoint not configured")
                return False
            if not settings.azure_openai_api_key:
                print("Azure OpenAI API key not configured")
                return False
            if not settings.azure_openai_deployment:
                print("Azure OpenAI deployment not configured")
                return False
        else:
            # Check standard OpenAI requirements
            if not settings.llm_api_key:
                print("LLM API key not configured")
                return False

        # Try to create model instance
        get_llm_model()
        return True
    except Exception as e:
        print(f"LLM configuration validation failed: {e}")
        return False

