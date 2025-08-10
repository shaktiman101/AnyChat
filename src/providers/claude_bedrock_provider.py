import os
import json
from typing import List, Dict, Optional, Generator
import boto3
from botocore.exceptions import ClientError
from .base_provider import BaseProvider


class ClaudeBedrockProvider(BaseProvider):
    """Provider for Anthropic Claude models via Amazon Bedrock."""
    
    def __init__(
        self, 
        aws_access_key: Optional[str] = None,
        aws_secret_key: Optional[str] = None,
        aws_region: Optional[str] = None
    ):
        """Initialize the Claude Bedrock provider.
        
        Args:
            aws_access_key: AWS access key ID (optional, will use environment variable if not provided)
            aws_secret_key: AWS secret access key (optional, will use environment variable if not provided)
            aws_region: AWS region (optional, will use environment variable if not provided)
        """
        self.aws_access_key = aws_access_key or os.environ.get("AWS_ACCESS_KEY_ID")
        self.aws_secret_key = aws_secret_key or os.environ.get("AWS_SECRET_ACCESS_KEY")
        self.aws_region = aws_region or os.environ.get("AWS_REGION", "us-west-2")
        
        self.client = None
        if self.aws_access_key and self.aws_secret_key:
            try:
                self.client = boto3.client(
                    service_name='bedrock-runtime',
                    region_name=self.aws_region,
                    aws_access_key_id=self.aws_access_key,
                    aws_secret_access_key=self.aws_secret_key
                )
            except Exception as e:
                print(f"Error initializing Bedrock client: {e}")
    
    def get_name(self) -> str:
        """Return the name of the provider."""
        return "Claude (Bedrock)"
    
    def is_available(self) -> bool:
        """Check if AWS Bedrock is configured and available."""
        return self.client is not None
    
    def list_models(self) -> List[Dict[str, str]]:
        """Get a list of available Claude models on Amazon Bedrock."""
        if not self.is_available():
            return []
        
        # Bedrock model IDs for Claude models
        models = [
            {
                "id": "anthropic.claude-3-sonnet-20240229-v1:0",
                "name": "Claude 3 Sonnet",
                "provider": self.get_name()
            },
            {
                "id": "anthropic.claude-3-haiku-20240307-v1:0",
                "name": "Claude 3 Haiku",
                "provider": self.get_name()
            },
            {
                "id": "anthropic.claude-3-opus-20240229-v1:0",
                "name": "Claude 3 Opus",
                "provider": self.get_name()
            },
            {
                "id": "anthropic.claude-3-5-sonnet-20240620-v1:0",
                "name": "Claude 3.5 Sonnet",
                "provider": self.get_name()
            },
            {
                "id": "anthropic.claude-instant-v1",
                "name": "Claude Instant",
                "provider": self.get_name()
            }
        ]
        
        return models
    
    def generate_response(self, model_id: str, prompt: str) -> str:
        """Generate a response using a Claude model via Amazon Bedrock.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Returns:
            The generated text response
        """
        if not self.is_available():
            return "AWS credentials for Bedrock not configured"
        
        try:
            # Prepare the request body according to Claude's API format
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "temperature": 0.7,
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            }
            
            # Convert the request body to a JSON string
            body = json.dumps(request_body)
            
            # Invoke the Bedrock model
            response = self.client.invoke_model(
                modelId=model_id,
                body=body
            )
            
            # Parse the response
            response_body = json.loads(response.get('body').read())
            
            # Extract the generated text from the response
            generated_text = response_body.get('content', [{}])[0].get('text', '')
            
            return generated_text
            
        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', 'Unknown')
            error_message = e.response.get('Error', {}).get('Message', str(e))
            return f"AWS Bedrock Error ({error_code}): {error_message}"
        except Exception as e:
            return f"Error: {str(e)}"
            
    def generate_stream(self, model_id: str, prompt: str) -> Generator[str, None, None]:
        """Generate a streaming response using a Claude model via Amazon Bedrock.
        
        Args:
            model_id: The ID of the model to use
            prompt: The user's input prompt
            
        Yields:
            Chunks of the generated text response as they become available
        """
        if not self.is_available():
            yield "AWS credentials for Bedrock not configured"
            return
            
        try:
            # Prepare the request body according to Claude's API format
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "temperature": 0.7,
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            }
            
            # Convert the request body to a JSON string
            body = json.dumps(request_body)
            
            # Invoke the Bedrock model with streaming
            response = self.client.invoke_model_with_response_stream(
                modelId=model_id,
                body=body
            )
            
            # Process the streaming response
            for event in response.get('body'):
                # Check if we have a chunk
                if 'chunk' in event:
                    chunk_data = json.loads(event['chunk']['bytes'].decode())
                    if 'content' in chunk_data and len(chunk_data['content']) > 0:
                        # Get the text from the content
                        for content_item in chunk_data['content']:
                            if content_item.get('type') == 'text' and 'text' in content_item:
                                yield content_item['text']
                
        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', 'Unknown')
            error_message = e.response.get('Error', {}).get('Message', str(e))
            yield f"AWS Bedrock Error ({error_code}): {error_message}"
        except Exception as e:
            yield f"Error: {str(e)}"