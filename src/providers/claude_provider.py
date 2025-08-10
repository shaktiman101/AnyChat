import os
from typing import List, Dict, Optional, Generator
import anthropic
import boto3
from .base_provider import BaseProvider


class ClaudeProvider(BaseProvider):
    """Provider for Anthropic Claude models."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Claude provider.
        
        Args:
            api_key: Anthropic API key (optional, will use environment variable if not provided)
        """
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.client = None
        if self.api_key:
            self.client = anthropic.Anthropic(api_key=self.api_key)
    
    def get_name(self) -> str:
        """Return the name of the provider."""
        return "Claude"
    
    def is_available(self) -> bool:
        """Check if the Claude API is configured and available."""
        return self.api_key is not None
    
    def list_models(self) -> List[Dict[str, str]]:
        """Get a list of available Claude models."""
        bedrock = boto3.client("bedrock", region_name="us-east-1")

        raw_models = bedrock.list_foundation_models(
            byProvider="anthropic"
        )["modelSummaries"]

        models = []
        for model in raw_models:
            model_id = f"us.{model['modelId']}"
            models.append({
                "id": model_id,
                "name": model_id,
                "provider": self.get_name()
            })
        return models

    
    def generate_response(self, model_id: str, prompt: str) -> str:
        """Generate a response using a Claude model.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Returns:
            The generated text response
        """
        if not self.is_available():
            return "Claude API key not configured"
        
        try:
            message = self.client.messages.create(
                model=model_id,
                max_tokens=1000,
                temperature=0.7,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return message.content[0].text
        except Exception as e:
            return f"Error: {str(e)}"
            
    def generate_stream(self, model_id: str, prompt: str) -> Generator[str, None, None]:
        """Generate a streaming response using a Claude model.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Yields:
            Chunks of the generated text response as they become available
        """
        if not self.is_available():
            yield "Claude API key not configured"
            return
            
        try:
            with self.client.messages.stream(
                model=model_id,
                max_tokens=1000,
                temperature=0.7,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            ) as stream:
                for chunk in stream:
                    if chunk.type == "content_block_delta" and chunk.delta.type == "text":
                        yield chunk.delta.text
        except Exception as e:
            yield f"Error: {str(e)}"