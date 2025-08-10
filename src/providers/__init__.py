from typing import Dict, List, Type

from .base_provider import BaseProvider
from .openai_provider import OpenAIProvider
from .gemini_provider import GeminiProvider
from .claude_provider import ClaudeProvider
from .claude_bedrock_provider import ClaudeBedrockProvider


def get_all_providers() -> List[BaseProvider]:
    """Get instances of all available providers.
    
    Returns:
        List of provider instances
    """
    return [
        OpenAIProvider(),
        GeminiProvider(),
        ClaudeProvider(),
        ClaudeBedrockProvider()  # Using both direct Claude API and Amazon Bedrock
    ]


def get_available_providers() -> List[BaseProvider]:
    """Get instances of providers that are properly configured.
    
    Returns:
        List of configured provider instances
    """
    providers = get_all_providers()
    return [provider for provider in providers if provider.is_available()]


def get_all_models() -> List[Dict[str, str]]:
    """Get a list of all available models from all configured providers.
    
    Returns:
        List of dictionaries with model information
    """
    providers = get_available_providers()
    all_models = []
    
    for provider in providers:
        try:
            provider_models = provider.list_models()
            all_models.extend(provider_models)
        except Exception as e:
            print(f"Error getting models from {provider.get_name()}: {e}")
    
    return all_models