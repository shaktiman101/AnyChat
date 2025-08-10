import os
import sys
from typing import List, Dict, Optional, Generator
import openai
from .base_provider import BaseProvider


class OpenAIProvider(BaseProvider):
    """Provider for OpenAI models."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the OpenAI provider.
        
        Args:
            api_key: OpenAI API key (optional, will use environment variable if not provided)
        """
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = None
        self.is_old_api = not hasattr(openai, 'OpenAI')  # Check if using older version
        
        if self.api_key:
            if self.is_old_api:
                # For older versions of the OpenAI package (<1.0.0)
                openai.api_key = self.api_key
                self.client = openai
            else:
                # For newer versions of the OpenAI package (>=1.0.0)
                self.client = openai.OpenAI(api_key=self.api_key)
    
    def get_name(self) -> str:
        """Return the name of the provider."""
        return "OpenAI"
    
    def is_available(self) -> bool:
        """Check if the OpenAI API is configured and available."""
        return self.api_key is not None
    
    def list_models(self) -> List[Dict[str, str]]:
        """Get a list of available OpenAI models."""
        if not self.is_available():
            return []
        
        models = []
        models_data = self.client.models.list()
        
        # Add GPT models that aren't already in our list
        model_ids = [m["id"] for m in models]
        for model in models_data.data:
            model_id = model.id
            if "gpt" in model_id.lower() and model_id not in model_ids:
                models.append({
                    "id": model_id,
                    "name": model_id,
                    "provider": self.get_name()
                })
            
        return models
    
    def generate_response(self, model_id: str, prompt: str) -> str:
        """Generate a response using an OpenAI model.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Returns:
            The generated text response
        """
        if not self.is_available():
            return "OpenAI API key not configured"
        
        try:
            # Check if model_id contains "gpt-4o" to use max_completion_tokens
            is_gpt5 = "gpt-5" in model_id.lower()
            if is_gpt5:
                kwargs = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": True
                }
                kwargs["max_completion_tokens"] = 1000
                
            else:
                kwargs = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "stream": True
                }
                kwargs["max_tokens"] = 1000
                
            response = self.client.chat.completions.create(**kwargs)
            return response.choices[0].message.content
        except Exception as e:
            return f"Error: {str(e)}"
            
    def generate_stream(self, model_id: str, prompt: str) -> Generator[str, None, None]:
        """Generate a streaming response using an OpenAI model.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Yields:
            Chunks of the generated text response as they become available
        """
        if not self.is_available():
            yield "OpenAI API key not configured"
            return
            
        try:
            # Check if model_id contains "gpt-4o" to use max_completion_tokens
            is_gpt5 = "gpt-5" in model_id.lower()

            if is_gpt5:
                kwargs = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": True
                }
                kwargs["max_completion_tokens"] = 1000
                
            else:
                kwargs = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "stream": True
                }
                kwargs["max_tokens"] = 1000
                
            stream = self.client.chat.completions.create(**kwargs)
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"Error: {str(e)}"