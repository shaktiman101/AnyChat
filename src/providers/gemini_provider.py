import os
from typing import List, Dict, Optional
import google.generativeai as genai
from .base_provider import BaseProvider


class GeminiProvider(BaseProvider):
    """Provider for Google Gemini models."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Gemini provider.
        
        Args:
            api_key: Google AI API key (optional, will use environment variable if not provided)
        """
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if self.api_key:
            genai.configure(api_key=self.api_key)
    
    def get_name(self) -> str:
        """Return the name of the provider."""
        return "Gemini"
    
    def is_available(self) -> bool:
        """Check if the Gemini API is configured and available."""
        return self.api_key is not None
    
    def list_models(self) -> List[Dict[str, str]]:
        """Get a list of available Gemini models."""
        if not self.is_available():
            return []
        
        try:
            # Get models from the API
            available_models = genai.list_models()
            
            # Filter for Gemini models
            models = []
            for model in available_models:
                if "gemini" in model.name.lower():
                    model_id = model.name.split("/")[-1]
                    models.append({
                        "id": model_id,
                        "name": model_id,
                        "provider": self.get_name()
                    })
            
            return models
            
        except Exception as e:
            print(f"Error listing Gemini models: {e}")
            return []
    
    def generate_response(self, model_id: str, prompt: str) -> str:
        """Generate a response using a Gemini model.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Returns:
            The generated text response
        """
        if not self.is_available():
            return "Gemini API key not configured"
        
        try:
            model = genai.GenerativeModel(model_id)
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error: {str(e)}"