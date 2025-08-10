import asyncio
import threading
import time
from typing import List, Dict, Any, Generator

class StreamingManager:
    """Manages asynchronous streaming of model responses."""
    
    def __init__(self, process_query_func):
        """Initialize the streaming manager.
        
        Args:
            process_query_func: Function to process queries (should be async)
        """
        self.process_query = process_query_func
        self.active_tasks = {}
        self._lock = threading.Lock()
    
    def stream_responses(self, prompt: str, selected_models: List[str]) -> Generator[Dict[str, str], None, None]:
        """Stream responses from multiple models.
        
        Args:
            prompt: The user's input prompt
            selected_models: List of model IDs to query
            
        Yields:
            Dictionary mapping status and responses
        """
        if not prompt or not selected_models:
            yield {
                "status": "Error",
                "responses": {},
                "message": "No prompt or models selected"
            }
            return
            
        # Initialize responses dict
        responses = {model_id: "Waiting for response..." for model_id in selected_models}
        
        # Create an event loop in a separate thread
        loop = asyncio.new_event_loop()
        
        # Function to run in thread
        def run_async_tasks():
            asyncio.set_event_loop(loop)
            tasks = {}
            
            for model_id in selected_models:
                if "|" not in model_id:
                    continue
                    
                provider, model = model_id.split("|", 1)
                
                # Create task for this model
                async def fetch_response(mid, prov, mod):
                    try:
                        # Simulate API call - replace with actual provider call
                        # This would be the actual async call to the model
                        await asyncio.sleep(2 + (hash(mid) % 5))  # Random delay
                        return f"Response from {prov} model {mod}"
                    except Exception as e:
                        return f"Error: {str(e)}"
                
                tasks[model_id] = asyncio.ensure_future(fetch_response(model_id, provider, model))
            
            # Run until all tasks complete or timeout
            try:
                pending = set(tasks.values())
                timeout = 60  # 60 second timeout
                start_time = time.time()
                
                while pending and (time.time() - start_time < timeout):
                    # Wait for completed tasks
                    done, pending = loop.run_until_complete(
                        asyncio.wait(pending, timeout=0.1, return_when=asyncio.FIRST_COMPLETED)
                    )
                    
                    # Process completed tasks
                    for task in done:
                        # Find which model this task belongs to
                        for model_id, t in tasks.items():
                            if t == task:
                                try:
                                    result = task.result()
                                    # Update response
                                    with self._lock:
                                        responses[model_id] = result
                                except Exception as e:
                                    with self._lock:
                                        responses[model_id] = f"Error: {str(e)}"
                                break
            finally:
                # Cancel any remaining tasks
                for task in pending:
                    task.cancel()
                
                # Close the loop
                loop.close()
        
        # Start thread
        thread = threading.Thread(target=run_async_tasks)
        thread.daemon = True
        thread.start()
        
        # Yield initial state
        yield {
            "status": "Processing",
            "responses": dict(responses),
            "message": f"Processing {len(selected_models)} models..."
        }
        
        # Continue yielding updates until all responses are ready
        waiting = set(selected_models)
        max_time = 60  # 60 second maximum wait
        start_time = time.time()
        
        while waiting and (time.time() - start_time < max_time):
            # Sleep a bit to avoid too many updates
            time.sleep(0.5)
            
            # Check if any responses are ready
            with self._lock:
                current_responses = dict(responses)
            
            # Remove completed responses from waiting set
            for model_id in list(waiting):
                response = current_responses.get(model_id)
                if response and response != "Waiting for response...":
                    waiting.remove(model_id)
            
            # Yield current state
            yield {
                "status": "Processing" if waiting else "Complete",
                "responses": current_responses,
                "message": f"Processing... ({len(selected_models) - len(waiting)}/{len(selected_models)} complete)"
            }
            
            # If all responses are ready, break
            if not waiting:
                break
        
        # Final yield
        with self._lock:
            final_responses = dict(responses)
            
        # Mark any remaining waiting responses as timed out
        for model_id in waiting:
            final_responses[model_id] = "Timed out waiting for response"
        
        yield {
            "status": "Complete",
            "responses": final_responses,
            "message": "Done"
        }
        
        # Wait for thread to finish
        thread.join(timeout=0.1)