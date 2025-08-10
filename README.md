# AnyChat

AnyChat is a chatbot UI application that allows you to compare responses from multiple AI models simultaneously. It supports OpenAI (GPT), Google (Gemini), and Anthropic Claude models via Amazon Bedrock.

## Features

1. Lists all available models from each configured provider
2. Allows users to select multiple models from the available list
3. Routes the query to all selected models in parallel
4. Shows the response of individual models on screen

## Installation

1. Clone this repository:
   ```
   git clone https://github.com/yourusername/AnyChat.git
   cd AnyChat
   ```

2. Install dependencies:
   ```
   pip install -r AnyChat/requirements.txt
   ```

3. Copy the example environment file and add your API keys:
   ```
   cp .env.example .env
   ```
   
   Then edit the `.env` file and add your API keys.

## Usage

Run the application:

```
python run.py
```

This will launch a web interface in debug mode where you can:
1. Select models from different providers
2. Enter your query
3. Submit and view responses from all selected models

### Command-line Options

The application supports several command-line options:

```
python run.py [options]
```

Available options:
- `--debug` - Run in debug mode (default)
- `--no-debug` - Run in production mode
- `--port PORT` - Specify the port to run on (default: 7860)
- `--host HOST` - Specify the host to bind to (default: 0.0.0.0)
- `--share` - Create a public URL for sharing

## Requirements

- Python 3.8 or higher
- API keys for the providers you want to use:
  - OpenAI: https://platform.openai.com/api-keys
  - Google Gemini: https://ai.google.dev/
  - Anthropic Claude via Amazon Bedrock: https://aws.amazon.com/bedrock/

## License

MIT