import gradio as gr
from typing import List, Dict, Callable, Tuple
import asyncio


def create_model_selection_ui(models: List[Dict[str, str]]) -> Dict[str, gr.CheckboxGroup]:
    """Create checkbox groups for model selection, organized by provider.
    
    Args:
        models: List of dictionaries containing model information
        
    Returns:
        Dictionary mapping provider names to their checkbox group components
    """
    # Group models by provider
    providers = {}
    for model in models:
        provider = model["provider"]
        if provider not in providers:
            providers[provider] = []
        providers[provider].append(model)
    
    # Create a dictionary to store checkbox groups for each provider
    checkbox_groups = {}
    
    with gr.Column():
        gr.Markdown("### Select Models")
        
        for provider_name, provider_models in providers.items():
            # Sort models with latest versions at top
            # This attempts to sort by version numbers or dates in model ID/name
            sorted_models = sorted(
                provider_models,
                key=lambda m: m["id"].split("-")[-1] if "-" in m["id"] else m["id"],  # Sort by version part of ID
                reverse=True  # Reverse to get latest first
            )
            
            choices = []
            for model in sorted_models:
                choice_label = f"{model['name']} ({model['id']})"
                choice_value = f"{provider_name}|{model['id']}"
                choices.append((choice_label, choice_value))
            
            # Create checkbox group for this provider in a scrollable container
            with gr.Accordion(f"{provider_name} Models", open=True):
                checkbox_groups[provider_name] = gr.CheckboxGroup(
                    choices=choices,
                    label="",
                    info=f"Select one or more {provider_name} models",
                    container=True,
                    elem_classes=["model-selector"]
                )
    
    return checkbox_groups


def create_input_ui() -> gr.Textbox:
    """Create the input textbox for user queries.
    
    Returns:
        Gradio textbox component for user input
    """
    return gr.Textbox(
        label="Your Question",
        placeholder="Type your question here...",
        lines=3
    )


def create_output_ui(models: List[Dict[str, str]]) -> Dict[str, gr.Textbox]:
    """Create output textboxes for each model's response, organized by provider.
    
    Args:
        models: List of dictionaries containing model information
        
    Returns:
        Dictionary mapping model IDs to Gradio textbox components
    """
    output_components = {}
    
    # Group models by provider
    providers = {}
    for model in models:
        provider = model["provider"]
        if provider not in providers:
            providers[provider] = []
        providers[provider].append(model)
    
    # Create output components organized by provider
    for provider_name, provider_models in providers.items():
        # Sort models with latest versions at top (same sorting as model selection)
        sorted_models = sorted(
            provider_models,
            key=lambda m: m["id"].split("-")[-1] if "-" in m["id"] else m["id"],  # Sort by version part of ID
            reverse=True  # Reverse to get latest first
        )
            
        with gr.Accordion(f"{provider_name} Responses", open=True):
            for model in sorted_models:
                model_id = f"{model['provider']}|{model['id']}"
                label = f"{model['name']}"
                output_components[model_id] = gr.Textbox(
                    label=label,
                    lines=10,
                    max_lines=30,
                    interactive=False,
                    visible=False,
                    elem_classes=["response-container"]
                )
    
    return output_components


def create_ui(
    models: List[Dict[str, str]],
    submit_callback: Callable,
    stream_callback: Callable
) -> gr.Blocks:
    """Create the complete UI for the MultiGPT application.
    
    Args:
        models: List of dictionaries containing model information
        submit_callback: Function to call when the submit button is pressed
        stream_callback: Function to call for streaming responses
        
    Returns:
        Gradio interface
    """
    with gr.Blocks(title="MultiGPT") as interface:
        # Add custom CSS for scrollable containers
        gr.HTML("""
        <style>
            /* Fix scrollable checkbox */
            .model-selector {
                max-height: 300px;
                overflow-y: auto;
                overflow-x: hidden;
                border: 1px solid #e0e0e0;
                border-radius: 5px;
                padding: 5px;
            }
            
            /* Hide any nested scrollbars */
            .model-selector > div {
                overflow: visible !important;
                height: auto !important;
                max-height: none !important;
            }
            
            /* Improve checkbox appearance */
            .model-selector label {
                display: block;
                padding: 5px 0;
                margin-bottom: 2px;
            }
            
            /* Response containers */
            .response-container {
                min-height: 200px;
            }
            
            /* Selected model indicator */
            .selected-model {
                background-color: #f0f7ff;
                border-left: 3px solid #2b6cb0;
            }
        </style>
        """)
        
        gr.Markdown("# MultiGPT")
        gr.Markdown("Compare responses from multiple AI models simultaneously")
        
        # Status indicator
        status = gr.Textbox(label="Status", value="Ready", interactive=False)
        
        with gr.Row():
            # Model selection on the left side
            with gr.Column(scale=1):
                checkbox_groups = create_model_selection_ui(models)
                
            # Input and output on the right side
            with gr.Column(scale=3):
                # Input area
                input_text = create_input_ui()
                
                # Add streaming toggle
                streaming_checkbox = gr.Checkbox(
                    label="Enable Streaming", 
                    value=False,  # Default to non-streaming for compatibility
                    info="Show responses as they arrive"
                )
                
                with gr.Row():
                    submit_button = gr.Button("Submit", variant="primary")
                    clear_button = gr.Button("Clear")
                
                # Create output components dynamically
                output_components = create_output_ui(models)
        
        # Create a simple function to collect selected models from checkbox groups
        def get_selected_models(*checkbox_values):
            selected = []
            for selections in checkbox_values:
                if selections:
                    selected.extend(selections)
            return selected
            
        # Simple submission
        def process_submission(prompt, use_streaming, *checkbox_values):
            # Get selected models
            selected_models = get_selected_models(*checkbox_values)
            
            if not selected_models:
                return gr.update(value="No models selected"), {}
                
            # Get responses directly from query manager
            responses = submit_callback(prompt, selected_models)
            
            # Prepare response dictionary
            output_updates = {}
            
            # Update visibility for all components
            for model_id in output_components.keys():
                if model_id in selected_models:
                    # Find the response for this model
                    model_index = selected_models.index(model_id) if model_id in selected_models else -1
                    if model_index >= 0 and model_index < len(responses):
                        response = responses[model_index]
                    else:
                        response = "No response received"
                    output_updates[model_id] = gr.update(value=response, visible=True)
                else:
                    output_updates[model_id] = gr.update(visible=False)
            
            return gr.update(value="Done!"), output_updates
                
        def clear_all_outputs():
            # Clear all outputs
            output_updates = {}
            for model_id in output_components.keys():
                output_updates[model_id] = gr.update(value="", visible=False)
                
            return gr.update(value="Ready"), output_updates
            
        # Connect submit button to process submission
        submit_button.click(
            fn=process_submission,
            inputs=[input_text, streaming_checkbox] + list(checkbox_groups.values()),
            outputs=[status, gr.State({})]  # Use State to avoid output mismatch
        ).then(
            # Then use the UI to update individual components
            lambda s, updates: [s] + [
                updates.get(model_id, gr.update(visible=False))
                for model_id in output_components.keys()
            ],
            inputs=[status, gr.State({})],
            outputs=[status] + list(output_components.values())
        )
        
        # Connect clear button
        clear_button.click(
            fn=clear_all_outputs,
            inputs=[],
            outputs=[status, gr.State({})]
        ).then(
            # Then use the UI to update individual components
            lambda s, updates: [s] + [
                updates.get(model_id, gr.update(visible=False))
                for model_id in output_components.keys()
            ],
            inputs=[status, gr.State({})],
            outputs=[status] + list(output_components.values())
        )
    
    return interface