from abc import ABC, abstractmethod
from typing import List, Dict, Any, Generator


class BaseProvider(ABC):
    """Base class for all AI providers."""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return the name of the provider."""
        pass
    
    @abstractmethod
    def list_models(self) -> List[Dict[str, str]]:
        """Return a list of available models.
        
        Returns:
            List of dictionaries with model information:
            [
                {"id": "model_id", "name": "Model Name", "provider": "Provider Name"},
                ...
            ]
        """
        pass
    
    @abstractmethod
    def generate_response(self, model_id: str, prompt: str) -> str:
        """Generate a response from the specified model.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Returns:
            The generated text response
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is properly configured and available.
        
        Returns:
            True if the provider is available, False otherwise
        """
        pass
        
    @abstractmethod
    def generate_stream(self, model_id: str, prompt: str) -> Generator[str, None, None]:
        """Generate a streaming response from the specified model.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Yields:
            Chunks of the generated text response as they become available
        """
        pass