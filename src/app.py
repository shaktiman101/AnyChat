import os
import sys
from dotenv import load_dotenv
import gradio as gr

from .providers import get_all_providers
from .ui import QueryManager
from .ui.simple_ui import create_ui


def main():
    """Main entry point for the MultiGPT application."""
    # Load environment variables from .env file if it exists
    load_dotenv()
    
    # Initialize providers
    providers = get_all_providers()
    available_providers = [p for p in providers if p.is_available()]
    
    if not available_providers:
        print("No API keys configured. Please set up at least one of these environment variables:")
        print("  - OPENAI_API_KEY for OpenAI")
        print("  - GOOGLE_API_KEY for Gemini")
        print("  - AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION for Claude on Amazon Bedrock")
        return 1
    
    # Initialize query manager
    query_manager = QueryManager(available_providers)
    models = query_manager.get_all_models()
    
    if not models:
        print("No models found from the available providers.")
        return 1
        
    print(f"Found {len(models)} models from {len(available_providers)} providers")
    
    # Create simplified UI
    interface = create_ui(
        models=models,
        submit_func=query_manager.submit_query
    )
    
    # Get configuration from environment variables
    debug_mode = os.environ.get("MULTIGPT_DEBUG", "true").lower() == "true"
    server_port = int(os.environ.get("MULTIGPT_PORT", "7860"))
    server_host = os.environ.get("MULTIGPT_HOST", "0.0.0.0")
    share_enabled = os.environ.get("MULTIGPT_SHARE", "false").lower() == "true"
    
    # Print debug information
    if debug_mode:
        print("\n--- Debug Mode Enabled ---")
        print(f"Server running at: http://{server_host}:{server_port}")
        print(f"Public sharing: {'Enabled' if share_enabled else 'Disabled'}")
        print("Available providers:", ", ".join([p.get_name() for p in available_providers]))
        print("-------------------------\n")
    
    # Launch the interface
    interface.launch(
        share=share_enabled, 
        inbrowser=True, 
        debug=debug_mode,
        server_name=server_host,
        server_port=server_port
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())