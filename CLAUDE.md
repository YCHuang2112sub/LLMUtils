# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LLMUtils is a Python library for interacting with various Large Language Models (LLMs) with advanced features like:
- Unified interface for multiple LLM providers (OpenAI, Claude, Gemini, Ollama, HuggingFace)
- Response validation and conditioning system
- Batch processing utilities
- Tool/function calling support
- Environment variable management

## Code Architecture

### Core Components

1. **llm_utils.py**: Main LLM interface module
   - Provides unified calling functions for different models
   - Implements retry logic with JSON validation
   - Handles token usage logging
   - Key functions: `default_call_model`, `call_sonnet4_model`, `call_gemini_model`, `call_ollama_llama3_2_model`

2. **llm_claude_utils.py**: Claude-specific utilities
   - Enhanced Claude API support with tool calling
   - `ClaudeResponseParser` for handling tool execution
   - Functions: `call_claude_model`, `call_sonnet4_model`, `call_opus4_model`

3. **llm_conditioner/llm_conditioner_utils.py**: Response validation system
   - Abstract `Conditioner` base class for custom validators
   - Built-in conditioners: `JSONResponseConditioner`, `KeysetConditioner`, `LLMJudgeConditioner`, `CompositeConditioner`
   - Used in `try_llm_with_conditioner()` for robust response handling

4. **Batch Processing**:
   - `claude_batch_process_utils.py`: Claude batch API support
   - `gemini_batch_process_utils.py`: Gemini concurrent batch processing

5. **Utilities**:
   - `env_utils.py`: Cross-platform .env file loading
   - `json_utils.py`: JSON sanitization and validation

### Key Design Patterns

- **Conditioner Pattern**: Modular validation system where responses pass through configurable validators
- **Retry Pattern**: Automatic retries with feedback for failed responses
- **Tool Execution Pattern**: Structured approach for LLM tool/function calling
- **Unified Interface**: Single API for multiple LLM providers

## Development Commands

Since this is a library without package configuration files, common usage patterns:

```python
# Load environment variables
import env_utils
env_vars = env_utils.load_env_file("../env")  # or "~/.env"
env_utils.set_env_vars(env_vars)

# Basic LLM call
from llm_utils import call_sonnet4_model
response = call_sonnet4_model(
    system_prompt="You are a helpful assistant",
    conversation=[{"role": "user", "content": "Hello"}],
    LLM_parameters={"temperature": 0.7}
)

# With conditioner for JSON validation
from llm_utils import try_llm_with_conditioner
from llm_conditioner.llm_conditioner_utils import KeysetConditioner

result = try_llm_with_conditioner(
    conversation=[{"role": "user", "content": "Return JSON with 'status' and 'data'"}],
    system_prompt="Return only valid JSON",
    conditioner=KeysetConditioner(required_keys={"status", "data"}),
    call_model=call_sonnet4_model
)
```

## Testing

No formal test framework detected. To test functionality:

```python
# Test individual modules
python lib/llm_utils.py  # Has __main__ example
python lib/llm_claude_utils.py  # Has example_tool_usage()
python lib/llm_conditioner/llm_conditioner_utils.py  # Has test examples
```

## Environment Setup

Required environment variables (set in .env file):
- `OPENAI_API_KEY`: For OpenAI models
- `ANTHROPIC_API_KEY`: For Claude models  
- `GEMINI_API_KEY`: For Google Gemini models
- `OPENAI_MODEL`: Optional, defaults to 'gpt-4o-mini'

The library supports multiple .env formats:
- PowerShell: `$env:VAR = "value"`
- Bash/Linux: `export VAR="value"` or `VAR=value`

## Important Notes

- Token usage is logged to `log_llm_token_usage.json` for monitoring
- Default timeout for Ollama is 120 seconds
- Claude models have 32000 max token limit
- Tool functions must accept **kwargs unpacking
- Conditioners can be composed for complex validation workflows