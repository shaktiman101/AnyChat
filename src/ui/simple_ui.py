import gradio as gr
from typing import List, Dict, Callable, Generator
import time
import asyncio

def create_ui(models, submit_func):
    """Create a simple UI for the MultiGPT application with scrollable model lists."""
    
    # Group models by provider
    providers = {}
    for model in models:
        provider = model["provider"]
        if provider not in providers:
            providers[provider] = []
        providers[provider].append(model)
    
    # Create UI
    with gr.Blocks(css="""
        .model-scrollable {
            max-height: 300px;
            overflow-y: auto !important;
            padding: 10px;
            margin-bottom: 10px;
        }
        .model-scrollable label {
            display: block;
            margin-bottom: 5px;
        }
        .response-markdown h3 {
            margin-top: 1em;
            padding-top: 0.5em;
            border-top: 1px solid #ccc;
        }
    """) as interface:
        gr.Markdown("# MultiGPT")
        gr.Markdown("Compare responses from multiple AI models simultaneously")
        
        with gr.Row():
            # Left column: Model selection
            with gr.Column(scale=1):
                gr.Markdown("### Select Models")
                
                # Create checkbox group for each provider
                checkbox_groups = {}
                for provider, provider_models in providers.items():
                    # Sort models
                    sorted_models = sorted(provider_models, 
                                          key=lambda m: m["id"], 
                                          reverse=True)
                    
                    # Create choices
                    choices = []
                    for model in sorted_models:
                        model_id = f"{provider}|{model['id']}"
                        choices.append((model["name"], model_id))
                    
                    # Add to checkbox group with scrollable container
                    with gr.Accordion(f"{provider} Models", open=True):
                        checkbox_groups[provider] = gr.CheckboxGroup(
                            choices=choices,
                            label="",
                            interactive=True,
                            container=True,
                            elem_classes=["model-scrollable"]
                        )
            
            # Right column: Input and output
            with gr.Column(scale=2):
                # Input area
                input_text = gr.Textbox(
                    label="Your Question",
                    placeholder="Type your question here...",
                    lines=3
                )
                
                # Submit buttons and options
                with gr.Row():
                    with gr.Column(scale=1):
                        submit_btn = gr.Button("Submit with streaming", variant="primary")
                        submit_no_stream_btn = gr.Button("Submit without streaming")
                        clear_btn = gr.Button("Clear")
                
                # Status indicator
                status = gr.Textbox(label="Status", value="Ready", interactive=False)
                
                # Output area
                gr.Markdown("### Responses")
                output_area = gr.Markdown(
                    value="",
                    label="",
                    elem_classes=["response-markdown"]
                )
        
        # Submit handler - simple non-streaming version
        def handle_submit(input_text, *checkbox_values):
            # Collect selected models
            selected_models = []
            for selections in checkbox_values:
                if selections:
                    selected_models.extend(selections)
            
            if not selected_models:
                return "No models selected", "Please select at least one model"
            
            try:
                # Update status
                status_update = "Processing request..."
                
                # Call the submit function
                results = submit_func(input_text, selected_models)
                
                # Format output
                output = []
                for i, model_id in enumerate(selected_models):
                    provider, model = model_id.split("|", 1)
                    if i < len(results):
                        output.append(f"### {provider}: {model}\n\n{results[i]}\n")
                    else:
                        output.append(f"### {provider}: {model}\n\nNo response received\n")
                
                return "Done", "\n".join(output)
            except Exception as e:
                return f"Error: {str(e)}", f"An error occurred: {str(e)}"
        
        # Separate function for updating responses progressively (simulated streaming)
        def handle_submit_with_updates(input_text, *checkbox_values):
            # Collect selected models
            selected_models = []
            for selections in checkbox_values:
                if selections:
                    selected_models.extend(selections)
            
            if not selected_models:
                return "No models selected", "Please select at least one model"
            
            # Start with waiting message
            status_value = f"Processing query for {len(selected_models)} models..."
            output_value = "### Processing...\n\nQuerying models, please wait..."
            
            # Get the responses from all models
            try:
                results = submit_func(input_text, selected_models)
                
                # Format the final output
                output_parts = []
                for i, model_id in enumerate(selected_models):
                    provider, model = model_id.split("|", 1)
                    if i < len(results):
                        output_parts.append(f"### {provider}: {model}\n\n{results[i]}\n")
                    else:
                        output_parts.append(f"### {provider}: {model}\n\nNo response received\n")
                
                output_value = "\n".join(output_parts)
                status_value = "Done!"
                
                return status_value, output_value
            except Exception as e:
                return f"Error: {str(e)}", f"An error occurred: {str(e)}"
        
        # Clear handler
        def clear_outputs():
            return "Ready", ""
        
        # Create separate functions for streaming and non-streaming modes
        
        # Non-streaming function
        def process_query_standard(input_text, *checkbox_values):
            # Collect selected models
            selected_models = []
            for selections in checkbox_values:
                if selections:
                    selected_models.extend(selections)
            
            if not selected_models:
                return "No models selected", "Please select at least one model"
            
            # Start with waiting message
            status_value = f"Processing query for {len(selected_models)} models..."
            
            try:
                # We need to use our own implementation since we can't directly access 
                # the async process_query method of the QueryManager
                
                # For non-streaming, we'll directly call the providers
                responses_dict = {}
                
                for model_id in selected_models:
                    if "|" not in model_id:
                        continue
                    
                    provider_name, model_name = model_id.split("|", 1)
                    
                    # Get access to the QueryManager's providers dictionary
                    if not hasattr(submit_func, 'providers'):
                        responses_dict[model_id] = "Error: Cannot access providers"
                        continue
                        
                    providers = submit_func.providers
                    
                    if provider_name not in providers:
                        responses_dict[model_id] = f"Error: Provider {provider_name} not found"
                        continue
                        
                    provider = providers[provider_name]
                    
                    try:
                        # Call the provider's generate_response method directly
                        response = provider.generate_response(model_name, input_text)
                        responses_dict[model_id] = response
                    except Exception as e:
                        responses_dict[model_id] = f"Error: {str(e)}"
                
                # Format output
                output_parts = []
                for model_id in selected_models:
                    provider, model = model_id.split("|", 1)
                    response = responses_dict.get(model_id, "No response received")
                    output_parts.append(f"### {provider}: {model}\n\n{response}\n")
                
                return "Done", "\n".join(output_parts)
            except Exception as e:
                return f"Error: {str(e)}", f"An error occurred: {str(e)}"
            
        # Streaming function
        def process_query_streaming(input_text, *checkbox_values):
            # Collect selected models
            selected_models = []
            for selections in checkbox_values:
                if selections:
                    selected_models.extend(selections)
            
            if not selected_models:
                return "No models selected", "Please select at least one model"
            
            # Start with waiting message
            status_value = f"Processing query for {len(selected_models)} models..."
            output_value = "### Processing...\n\nQuerying models, please wait..."
            
            yield status_value, output_value
            
            # Get streaming responses
            for results in submit_func(input_text, selected_models):
                # Format the output as it streams in
                output_parts = []
                for i, model_id in enumerate(selected_models):
                    provider, model = model_id.split("|", 1)
                    if i < len(results):
                        output_parts.append(f"### {provider}: {model}\n\n{results[i]}\n")
                    else:
                        output_parts.append(f"### {provider}: {model}\n\nWaiting for response...\n")
                
                output_value = "\n".join(output_parts)
                status_value = "Streaming..."
                
                yield status_value, output_value
            
            # Final status update
            yield "Complete", output_value
        
        # Connect the streaming submit button
        submit_btn.click(
            fn=process_query_streaming,
            inputs=[input_text] + list(checkbox_groups.values()),
            outputs=[status, output_area]
        )
        
        # Connect the non-streaming submit button
        submit_no_stream_btn.click(
            fn=process_query_standard,
            inputs=[input_text] + list(checkbox_groups.values()),
            outputs=[status, output_area]
        )
        
        # Connect the clear button
        clear_btn.click(
            fn=clear_outputs,
            inputs=[],
            outputs=[status, output_area]
        )
    
    return interface