import asyncio
import time
from typing import Dict, List, Any, Generator, Callable, Optional
import gradio as gr

from ..providers import BaseProvider


class QueryManager:
    """Manages queries to multiple AI models."""
    
    def __init__(self, providers: List[BaseProvider]):
        """Initialize the query manager.
        
        Args:
            providers: List of provider instances to use for queries
        """
        self.providers = {provider.get_name(): provider for provider in providers}
        self.models = {}
        
        # Get all models from providers
        for provider_name, provider in self.providers.items():
            for model in provider.list_models():
                model_id = f"{provider_name}|{model['id']}"
                self.models[model_id] = model
    
    def get_all_models(self) -> List[Dict[str, str]]:
        """Get list of all models from all providers.
        
        Returns:
            List of dictionaries containing model information
        """
        return list(self.models.values())
    
    async def _generate_response(self, provider_name: str, model_name: str, prompt: str) -> str:
        """Generate a response from a specific model asynchronously.
        
        Args:
            provider_name: Name of the provider
            model_name: ID of the model
            prompt: The user's input prompt
            
        Returns:
            The generated text response
        """
        if provider_name not in self.providers:
            return f"Error: Provider {provider_name} not found"
        
        provider = self.providers[provider_name]
        
        try:
            # Run the model in a separate thread to avoid blocking
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, 
                lambda: provider.generate_response(model_name, prompt)
            )
            return response
        except Exception as e:
            return f"Error: {str(e)}"
    
    async def process_query(
        self, 
        prompt: str, 
        selected_models: List[str]
    ) -> Dict[str, str]:
        """Process a query with multiple selected models.
        
        Args:
            prompt: The user's input prompt
            selected_models: List of model IDs to query (in format "provider|model_id")
            
        Returns:
            Dictionary mapping model IDs to responses
        """
        if not prompt or not selected_models:
            return {}
        
        # Parse selected model IDs
        model_tasks = []
        for model_id in selected_models:
            if "|" not in model_id:
                continue
                
            provider_name, model_name = model_id.split("|", 1)
            task = self._generate_response(provider_name, model_name, prompt)
            model_tasks.append((model_id, task))
        
        # Run all queries concurrently
        responses = {}
        for model_id, task in model_tasks:
            try:
                response = await task
                responses[model_id] = response
            except Exception as e:
                responses[model_id] = f"Error: {str(e)}"
        
        return responses
    
    def submit_query(self, prompt: str, selected_models: List[str]) -> Generator[List[str], None, None]:
        """Submit a query to multiple models and return the responses.
        
        This function now returns a generator for streaming responses.
        
        Args:
            prompt: The user's input prompt
            selected_models: List of selected model IDs
            
        Yields:
            Lists of strings containing the current state of each model's response
        """
        if not prompt or not selected_models:
            yield []
            return
        
        # Use the stream_query generator directly
        yield from self.stream_query(prompt, selected_models)
        
    def stream_query(self, prompt: str, selected_models: List[str]) -> Generator[List[gr.update], None, None]:
        """Stream responses from multiple models in real-time.
        
        This method implements true streaming from the providers' streaming APIs.
        
        Args:
            prompt: The user's input prompt
            selected_models: List of selected model IDs
            
        Returns:
            Generator yielding updates for the UI
        """
        if not prompt or not selected_models:
            yield []
            return
        
        # Initialize responses dictionary
        responses = {model_id: "" for model_id in selected_models}
        
        # Create streaming tasks
        streaming_tasks = {}
        for model_id in selected_models:
            if "|" not in model_id:
                continue
                
            provider_name, model_name = model_id.split("|", 1)
            if provider_name not in self.providers:
                responses[model_id] = f"Error: Provider {provider_name} not found"
                continue
                
            provider = self.providers[provider_name]
            streaming_tasks[model_id] = provider.generate_stream(model_name, prompt)
        
        # Function to update a specific model's response
        def update_response(model_id: str, chunk: str):
            responses[model_id] += chunk
            
        # Stream responses until all are complete
        active_tasks = set(streaming_tasks.keys())
        
        while active_tasks:
            # Process each active task
            completed_tasks = set()
            
            for model_id in active_tasks:
                try:
                    # Try to get the next chunk
                    chunk = next(streaming_tasks[model_id], None)
                    
                    if chunk is not None:
                        # Update the response
                        update_response(model_id, chunk)
                    else:
                        # Task is done
                        completed_tasks.add(model_id)
                except StopIteration:
                    # Task is done
                    completed_tasks.add(model_id)
                except Exception as e:
                    # An error occurred
                    update_response(model_id, f"\nError: {str(e)}")
                    completed_tasks.add(model_id)
            
            # Remove completed tasks
            active_tasks -= completed_tasks
            
            # Yield current state
            current_responses = []
            for model_id in selected_models:
                current_responses.append(responses.get(model_id, ""))
                
            yield current_responses