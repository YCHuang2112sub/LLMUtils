# LLMUtils

A comprehensive Python library for interacting with multiple Large Language Model (LLM) providers through a unified interface, featuring advanced response validation, batch processing, and tool calling capabilities.

## Features

- 🔌 **Unified Interface**: Single API for OpenAI, Claude (Anthropic), Gemini (Google), Ollama, and HuggingFace models
- ✅ **Response Validation**: Powerful conditioner system for validating and processing LLM responses
- 🔧 **Tool/Function Calling**: Built-in support for LLM tool usage (Claude, OpenAI)
- 📦 **Batch Processing**: Efficient batch operations for Claude and Gemini
- 🔄 **Retry Logic**: Automatic retries with feedback for failed responses
- 🌍 **Cross-Platform**: Environment variable management for Windows, Linux, macOS, and Android
- 📊 **Token Tracking**: Automatic logging of token usage for cost monitoring

## Installation

Clone the repository:

```bash
git clone git@github.com:YCHuang2112sub/LLMUtils.git
cd LLMUtils
```

## Quick Start

### 1. Environment Setup

Create a `.env` file in your project root or home directory:

```bash
# OpenAI
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4o-mini  # Optional, defaults to gpt-4o-mini

# Claude (Anthropic)
ANTHROPIC_API_KEY=your-anthropic-api-key

# Google Gemini
GEMINI_API_KEY=your-gemini-api-key
```

### 2. Basic Usage

```python
import sys
sys.path.append('path/to/LLMUtils/lib')

# Load environment variables
import env_utils
env_vars = env_utils.load_env_file("./env")  # or "~/.env"
env_utils.set_env_vars(env_vars)

# Simple LLM call
from llm_utils import default_call_model

conversation = [
    {"role": "user", "content": "What is the capital of France?"}
]

response = default_call_model(
    system_prompt="You are a helpful assistant",
    conversation=conversation
)
print(response)
```

### 3. Using Different Models

```python
from llm_utils import (
    call_gpt4o_model,
    call_sonnet4_model,
    call_gemini_2_5_flash_model,
    call_ollama_llama3_2_model
)

# OpenAI GPT-4
response = call_gpt4o_model(
    system_prompt="You are a coding assistant",
    conversation=conversation
)

# Claude Sonnet
response = call_sonnet4_model(
    system_prompt="You are a creative writer",
    conversation=conversation
)

# Google Gemini
response = call_gemini_2_5_flash_model(
    system_prompt="You are a data analyst",
    conversation=conversation
)
```

## Advanced Features

### Response Validation with Conditioners

The conditioner system ensures LLM responses meet your requirements:

```python
from llm_utils import try_llm_with_conditioner
from llm_conditioner.llm_conditioner_utils import (
    KeysetConditioner,
    CompositeConditioner,
    JSONResponseConditioner
)

# Ensure response has specific keys
result = try_llm_with_conditioner(
    conversation=[{"role": "user", "content": "Analyze this text sentiment"}],
    system_prompt="Return JSON with 'sentiment' and 'confidence' keys",
    conditioner=KeysetConditioner(required_keys={"sentiment", "confidence"}),
    call_model=default_call_model
)

# Combine multiple validators
composite = CompositeConditioner([
    JSONResponseConditioner(),  # Ensure valid JSON
    KeysetConditioner(required_keys={"title", "content", "tags"})
])

result = try_llm_with_conditioner(
    conversation=conversation,
    system_prompt=system_prompt,
    conditioner=composite,
    max_attempts=5
)
```

### Tool/Function Calling

```python
from llm_claude_utils import call_claude_model

# Define tools
def calculate(operation: str, a: float, b: float) -> float:
    operations = {
        "add": lambda x, y: x + y,
        "multiply": lambda x, y: x * y
    }
    return operations[operation](a, b)

tools = [{
    "name": "calculate",
    "description": "Perform calculations",
    "input_schema": {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": ["add", "multiply"]},
            "a": {"type": "number"},
            "b": {"type": "number"}
        },
        "required": ["operation", "a", "b"]
    }
}]

tool_functions = {"calculate": calculate}

# Call with tools
result = call_claude_model(
    conversation=[{"role": "user", "content": "What is 15 * 7?"}],
    tools=tools,
    tool_functions=tool_functions,
    return_full_response=True
)

print(f"Answer: {result['text']}")
print(f"Tool calls: {result['tool_results']}")
```

### Batch Processing

```python
from claude_batch_process_utils import ClaudeBatchProcessor

# Initialize processor
processor = ClaudeBatchProcessor(
    default_model="claude-sonnet-4-20250514",
    default_system_prompt="You are a helpful assistant"
)

# Add multiple requests
for i, question in enumerate(questions):
    processor.add_request(
        custom_id=f"req_{i}",
        user_prompt=question,
        model_args={"temperature": 0.7}
    )

# Process batch
results = processor.process_batch_with_fallback()
```

## Available Conditioners

- **JSONResponseConditioner**: Validates JSON format
- **KeysetConditioner**: Ensures required keys are present
- **LLMJudgeConditioner**: Uses another LLM to validate response quality
- **CompositeConditioner**: Combines multiple validators
- **JSONFormatChecker**: Validates JSON schema and structure

## Project Structure

```
LLMUtils/
├── lib/
│   ├── llm_utils.py                 # Main LLM interface
│   ├── llm_claude_utils.py          # Claude-specific utilities
│   ├── env_utils.py                 # Environment management
│   ├── json_utils.py                # JSON utilities
│   ├── claude_batch_process_utils.py # Claude batch processing
│   ├── gemini_batch_process_utils.py # Gemini batch processing
│   └── llm_conditioner/
│       ├── llm_conditioner_utils.py # Validation system
│       └── examples/
│           ├── example_conditioner_usage.py
│           └── example_conditioner_with_env.py
├── CLAUDE.md                        # Claude Code guidance
└── README.md                        # This file
```

## Examples

Check the `lib/llm_conditioner/examples/` directory for comprehensive examples:

- `example_conditioner_with_env.py`: Complete examples with environment setup
- `example_conditioner_usage.py`: Basic conditioner usage patterns

Run examples:

```bash
cd lib/llm_conditioner/examples
python example_conditioner_with_env.py
```

## Token Usage Tracking

Token usage is automatically logged to `log_llm_token_usage.json`:

```json
{
  "model": "gpt-4o-mini",
  "token_usage": {
    "prompt_tokens": 150,
    "completion_tokens": 50,
    "total_tokens": 200
  }
}
```

## Supported Models

### OpenAI
- GPT-4o
- GPT-4o-mini
- Any OpenAI model via `OPENAI_MODEL` env var

### Claude (Anthropic)
- Claude Sonnet 4
- Claude Opus 4
- Custom models via `model_name` parameter

### Google Gemini
- Gemini 2.5 Flash
- Gemini 2.5 Flash Preview
- Custom models via `model_name` parameter

### Local Models
- Ollama (Llama 3.2)
- HuggingFace (Llama 3.2 via Transformers)

## Error Handling

The library includes comprehensive error handling:

- Automatic retries with feedback
- Graceful degradation for missing API keys
- Detailed error messages for debugging
- Validation feedback for response improvement

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

This project is open source. Please check the repository for license details.

## Support

For issues, questions, or suggestions, please open an issue on GitHub:
https://github.com/YCHuang2112sub/LLMUtils/issues