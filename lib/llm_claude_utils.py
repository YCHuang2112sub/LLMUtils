#!/usr/bin/env python3
"""
Enhanced Claude LLM Call Functions with Tool Support

Integrates the ClaudeResponseParser tool functionality into the LLM call functions
for seamless tool usage and conversation management.
"""

import os
import anthropic
from typing import List, Dict, Any, Optional, Union, Tuple
from anthropic.types import Message, ToolUseBlock, TextBlock
import llm_utils

# Import the ClaudeResponseParser from your existing module
# from your_module import ClaudeResponseParser

class ClaudeResponseParser:
    """Parse and execute tool calls from Claude API responses"""
    
    def __init__(self, tool_functions=None, model: str = "claude-sonnet-4-20250514"):
        self.tool_functions = tool_functions or {}
        self.model = model
        
    def execute_and_respond_with_tool_result(self, response: Message, client, conversation_to_update: list) -> dict:
        """
        Execute tool calls from Claude response and manage conversation flow.
        
        conversation_to_update is expected not to takes in the input response, but only the conversation history.
        This function parses Claude's response for tool calls, executes them, and appends
        all interactions (tool calls, results, follow-up responses) to the conversation.
        
        Input Formats:
        --------------
        response: anthropic.types.Message
            Claude API response containing potential tool calls in content blocks
            
        client: anthropic.Anthropic
            Authenticated Claude API client for follow-up requests
            
        conversation_to_update: List[Dict[str, Any]]
            Ongoing conversation that will be mutated by appending:
            - Assistant messages with tool calls
            - User messages with tool results  
            - Final assistant responses
            Format: [{"role": "user/assistant", "content": str|List[Dict]}]
            
        Output Format:
        --------------
        Returns Dict[str, Any]:
        {
            'followup_response': Dict - Final Claude response as dictionary
            'tool_results': List[Dict] - All tool execution results:
                [
                    {
                        'tool_id': str,
                        'tool_name': str, 
                        'parameters': Dict[str, Any],
                        'result': Any,  # Success case
                        'error': str,   # Error case
                        'status': 'success'|'error'|'not_available'
                    }
                ]
        }
        
        Conversation Flow Logic:
        ------------------------
        1. Parse initial response for tool calls
        2. If tool calls found:
           - Append assistant message with tool_use blocks to conversation_to_update
           - Execute each tool function with provided parameters
           - Append user message with tool_result blocks to conversation_to_update
           - Send updated conversation to Claude for follow-up
           - Repeat until no more tool calls
        3. Append final assistant response to conversation_to_update
        
        Error Handling:
        ---------------
        try:
            # Tool execution with proper exception handling
            result = self.tool_functions[tool_name](**tool_input)
        except Exception as e:
            # Graceful error handling - continues execution
            # Error details added to tool_results and conversation
            
        Constraints:
        ------------
        - tool_functions must be callable with **kwargs unpacking
        - Tool names in response must match keys in self.tool_functions
        - conversation_to_update is mutated in-place (side effect)
        - Maximum recursion depth for tool calls (implicit via API limits)
        - Claude API rate limits and token limits apply
        
        Example Usage:
        --------------
        ```python
        parser = ClaudeResponseParser(tool_functions={'add': lambda a, b: a + b})
        conversation = [{"role": "user", "content": "What's 5 + 3?"}]
        
        # Initial Claude call (external)
        response = client.messages.create(...)
        
        # Execute tools and update conversation
        result = parser.execute_and_respond_with_tool_result(
            response, client, conversation
        )
        
        # conversation now contains:
        # [
        #   {"role": "user", "content": "What's 5 + 3?"},
        #   {"role": "assistant", "content": [{"type": "tool_use", ...}]},
        #   {"role": "user", "content": [{"type": "tool_result", ...}]}, 
        #   {"role": "assistant", "content": [{"type": "text", "text": "5 + 3 = 8"}]}
        # ]
        ```
        """
        import json
        tool_results = []
        followup_response = response
        
        while True:
            # Check if response has tool uses
            has_tool_uses = any(
                isinstance(block, ToolUseBlock) or (hasattr(block, 'type') and getattr(block, 'type', None) == 'tool_use')
                for block in followup_response.content
            )
            
            if has_tool_uses:
                # Add assistant's response with tool_use blocks to conversation
                assistant_content = []
                for block in followup_response.content:
                    if isinstance(block, TextBlock):
                        assistant_content.append({'type': 'text', 'text': block.text})
                    elif isinstance(block, ToolUseBlock):
                        assistant_content.append({
                            'type': 'tool_use',
                            'id': block.id,
                            'name': block.name,
                            'input': block.input
                        })
                    else:
                        raise NotImplementedError(f"Unknown block type: {block}")
                
                conversation_to_update.append({'role': 'assistant', 'content': assistant_content})
            else:
                pass

            tool_result_blocks = []
            new_tool_results = []
            
            # Find and execute tool calls, gather execution results
            # new_tool_results: delta update to the final tool_results
            # tool_result_blocks: current steps tool usage to put into conversation_messages
            for block in followup_response.content:
                if isinstance(block, ToolUseBlock):
                    tool_id = block.id
                    tool_name = block.name
                    tool_input = block.input
                    
                    if tool_name in self.tool_functions:
                        try:
                            result = self.tool_functions[tool_name](**tool_input)
                            new_tool_results.append({
                                'tool_id': tool_id,
                                'tool_name': tool_name,
                                'parameters': tool_input,
                                'result': result,
                                'status': 'success'
                            })
                            tool_result_blocks.append({
                                'type': 'tool_result',
                                'tool_use_id': tool_id,
                                'content': str(result)
                            })
                        except Exception as e:
                            new_tool_results.append({
                                'tool_id': tool_id,
                                'tool_name': tool_name,
                                'parameters': tool_input,
                                'error': str(e),
                                'status': 'error'
                            })
                            tool_result_blocks.append({
                                'type': 'tool_result',
                                'tool_use_id': tool_id,
                                'content': f"Error: {str(e)}"
                            })
                    else:
                        new_tool_results.append({
                            'tool_id': tool_id,
                            'tool_name': tool_name,
                            'parameters': tool_input,
                            'error': f'Tool function "{tool_name}" not available',
                            'status': 'not_available'
                        })
                        tool_result_blocks.append({
                            'type': 'tool_result',
                            'tool_use_id': tool_id,
                            'content': f'Error: Tool function "{tool_name}" not available'
                        })
            
            if tool_result_blocks:
                tool_results.extend(new_tool_results)
                
                # Add tool results as user message and get follow-up
                conversation_to_update.append({'role': 'user', 'content': tool_result_blocks})
                followup_response = client.messages.create(
                    model=self.model,
                    max_tokens=1000,
                    messages=conversation_to_update
                )
                
                # Check for more tool uses
                has_more_tool_uses = any(
                    isinstance(block, ToolUseBlock)
                    for block in followup_response.content
                )
                if not has_more_tool_uses:
                    break
            else:
                break

        for block in followup_response.content:
            content = []
            if isinstance(block, TextBlock):
                content.append({'type': 'text', 'text': block.text})
            # elif isinstance(block, ToolUseBlock):
            #     content.append({
            #         'type': 'tool_use',
            #         'id': block.id,
            #         'name': block.name,
            #         'input': block.input
            #     })
            else:
                raise NotImplementedError(f"Unknown block type: {block}")
            conversation_to_update.append({'role': 'assistant', 'content': content})
        
        # Convert response to dict
        if hasattr(followup_response, 'to_dict'):
            followup_response_obj = followup_response.to_dict()
        elif hasattr(followup_response, '__dict__'):
            followup_response_obj = dict(followup_response.__dict__)
        else:
            followup_response_obj = followup_response
            
        return {
            'followup_response': followup_response_obj,
            'tool_results': tool_results
        }

    def show_description(self) -> str:
        """
        Show a detailed description of the ClaudeResponseParser class.
        
        Returns:
            str: Detailed description of the class capabilities and usage
        """
        description = """
ClaudeResponseParser Class Description
=====================================

The ClaudeResponseParser is a powerful utility class designed to handle tool execution 
and conversation management when working with Claude API responses that contain tool calls.

In execute_and_respond_with_tool_result function:
conversation_to_update is expected not to takes in the input response, but only the conversation history.
execute_and_respond_with_tool_result parses Claude's response for tool calls, executes them, and appends
all interactions (tool calls, results, follow-up responses) to the conversation.


Key Features:
- **Tool Execution**: Automatically detects and executes tool calls from Claude responses
- **Error Handling**: Robust error handling for tool execution failures
- **Conversation Management**: Maintains conversation flow with tool results
- **Iterative Processing**: Handles multiple rounds of tool calls in a single conversation
- **Flexible Integration**: Easy integration with existing Claude API workflows

Core Components:
1. Tool Function Registry: Maps tool names to executable Python functions
2. Response Parser: Extracts tool calls from Claude API response blocks
3. Execution Engine: Safely executes tools with proper error handling
4. Result Formatter: Formats tool results for Claude's consumption
5. Conversation Flow: Manages the back-and-forth between Claude and tools

Supported Block Types:
- TextBlock: Standard text responses from Claude
- ToolUseBlock: Tool call requests with parameters
- ToolResultBlock: Results from executed tools

Use Cases:
- Mathematical calculations and computations
- API calls and data retrieval
- File system operations
- External service integrations
- Complex multi-step workflows
- Interactive problem solving

The parser ensures seamless integration between Claude's reasoning capabilities
and external tools, creating a powerful AI assistant ecosystem.
        """
        return description.strip()
    
    def show_introduction(self) -> str:
        """
        Show a brief introduction to the ClaudeResponseParser class.
        
        Returns:
            str: Brief introduction explaining what the class does
        """
        introduction = """
ClaudeResponseParser - Tool-Enabled Claude Assistant
===================================================

Welcome to ClaudeResponseParser! 🤖✨

This class bridges the gap between Claude's powerful reasoning and external tools,
enabling your AI assistant to:

🔧 Execute Functions: Call Python functions based on Claude's decisions
🔄 Handle Workflows: Manage complex multi-step tool interactions  
💬 Maintain Context: Keep conversation flow with tool results
🛡️ Error Recovery: Gracefully handle tool execution failures
🎯 Easy Integration: Simple setup with your existing Claude applications

Input Formats:
--------------

1. **tool_functions** (Dict[str, Callable]):
   ```python
   tool_functions = {
       'add_numbers': lambda a, b: a + b,
       'get_weather': get_weather_function,
       'calculate_distance': distance_calculator
   }
   ```

2. **tools** parameter for Claude API (List[Dict[str, Any]]):
   ```python
   tools = [
       {
           "name": "add_numbers",
           "description": "Add two numbers together", 
           "input_schema": {
               "type": "object",
               "properties": {
                   "a": {"type": "number", "description": "First number"},
                   "b": {"type": "number", "description": "Second number"}
               },
               "required": ["a", "b"]
           }
       }
   ]
   ```

3. **conversation** (List[Dict[str, str]]):
   ```python
   conversation = [
       {"role": "user", "content": "What's 15 + 27?"},
       {"role": "assistant", "content": "I'll calculate that for you."}
   ]
   ```

Quick Start Example:
```python
# Step 1: Define tool functions
def add_numbers(a: float, b: float) -> float:
    return a + b

# Step 2: Create parser with tool_functions mapping
parser = ClaudeResponseParser(tool_functions={'add_numbers': add_numbers})

# Step 3: Execute tools from Claude response
result = parser.execute_and_respond_with_tool_result(response, client, conversation)
```

Perfect for building AI assistants that can perform calculations, fetch data,
interact with APIs, manipulate files, and much more - all while maintaining
natural conversation flow.

Ready to supercharge your Claude assistant with tools? Let's get started! 🚀
        """
        return introduction.strip()


def call_claude_model(
    conversation: List[Dict[str, str]], 
    system_prompt: Optional[str] = None, 
    model_name: str = 'claude-sonnet-4-20250514',
    LLM_parameters: Dict[str, Any] = {},
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_functions: Optional[Dict[str, Any]] = None,
    return_full_response: bool = False
) -> Union[str, Dict[str, Any]]:
    """
    Enhanced Claude API call with tool support.
    
    Args:
        conversation: List of message dictionaries with 'role' and 'content'
        system_prompt: System prompt for the model
        model_name: Claude model to use
        LLM_parameters: Additional parameters for the API call
        tools: Tool definitions for Claude API (list of tool schema dicts)
        tool_functions: Dict of {function_name: function} for tool execution
        return_full_response: If True, returns dict with text, tool_results, etc.
        
    Returns:
        str: Model response text (default)
        Dict: Full response with tool results if return_full_response=True
        
    Raises:
        Exception: If API key is missing or API call fails
    """
    claude_api_key = os.environ.get('ANTHROPIC_API_KEY')
    
    if not claude_api_key:
        raise Exception("❌ ANTHROPIC_API_KEY not set")
    
    client = anthropic.Anthropic(api_key=claude_api_key)

    # Filter out any system messages from conversation since system prompt is passed separately
    filtered_messages = [msg for msg in conversation if msg.get('role') != 'system']
    
    # Set default parameters
    api_params = {
        'model': model_name,
        'messages': filtered_messages,
        'max_tokens': min(LLM_parameters.get('max_tokens', 4000), 32000),
        'temperature': LLM_parameters.get('temperature', 0.1),
        'top_p': LLM_parameters.get('top_p', 0.9),
    }
    
    # Add system prompt if provided
    if system_prompt:
        api_params['system'] = system_prompt
    
    # Add tools if provided
    if tools:
        api_params['tools'] = tools
    
    # Add any additional parameters
    for key, value in LLM_parameters.items():
        if key == 'max_tokens':
            api_params[key] = min(value, 32000)
        elif key not in ['temperature', 'top_p']:
            api_params[key] = value
    
    try:
        response = client.messages.create(**api_params)

        # print(f"response.content: {response.content}")
        
        # Log token usage (if you have this function)
        try:
            call_context = llm_utils.get_log_context_json()
            token_usage_dict = {
                "model": model_name,
                "token_usage": response.usage,
            }
            call_id = call_context["caller_file"]
            llm_utils.log_llm_token_usage(token_usage_dict, call_id)
        except:
            pass  # Skip logging if functions don't exist
        
        # Check if response contains tool calls
        has_tool_calls = any(isinstance(block, ToolUseBlock) for block in response.content)
        
        if has_tool_calls and tool_functions:
            # Use ClaudeResponseParser to handle tool execution
            parser = ClaudeResponseParser(tool_functions=tool_functions, model=model_name)
            
            # Create a copy of messages for tool handling
            # conversation_copy = filtered_messages.copy()
            
            # Execute tools and get follow-up response
            result = parser.execute_and_respond_with_tool_result(response, client, conversation)
            
            # Extract final text response
            final_response = result['followup_response']
            final_content = final_response.get('content', [])
            text_parts = []
            
            for block in final_content:
                if isinstance(block, dict) and block.get('type') == 'text':
                    text_parts.append(block.get('text', ''))
                    # conversation.append({'role': 'assistant', 'content': str(block.text)})
                elif hasattr(block, 'text'):
                    text_parts.append(block.text)
                    # conversation.append({'role': 'assistant', 'content': str(block.text)})
                else:
                    raise NotImplementedError(f"Unknown block type: {block}")
            
            final_text = ' '.join(text_parts) if text_parts else ''
            
            if return_full_response:
                return {
                    'text': final_text,
                    'tool_results': result['tool_results'],
                    'original_response': response,
                    'final_response': final_response,
                    'conversation_with_tools': conversation
                }
            else:
                return final_text
                
        else:
            # No tool calls or no tool functions provided - return text response
            text_parts = []
            for block in response.content:
                if isinstance(block, TextBlock):
                    text_parts.append(block.text)
                    conversation.append({'role': 'assistant', 'content': str(block.text)})
                else:
                    raise NotImplementedError(f"Unknown block type: {block}")
            

            final_text = ' '.join(text_parts) if text_parts else ''
            
            if return_full_response:
                return {
                    'text': final_text,
                    'tool_results': [],
                    'original_response': response,
                    'final_response': response,
                    'conversation_with_tools': filtered_messages
                }
            else:
                return final_text
                
    except anthropic.APIError as e:
        print(f"❌ Claude API Error: {e}")
        raise Exception(f"Claude API Error: {e}")
    except Exception as e:
        print(f"❌ Unexpected error calling Claude: {e}")
        raise Exception(f"Unexpected error calling Claude: {e}")


def call_sonnet4_model(
    system_prompt: str, 
    conversation: List[Dict[str, str]], 
    LLM_parameters: Dict[str, Any] = {},
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_functions: Optional[Dict[str, Any]] = None,
    return_full_response: bool = False
) -> Union[str, Dict[str, Any]]:
    """
    Call Claude Sonnet 4 with optional tool support (backward compatibility wrapper).
    
    Args:
        system_prompt: System prompt for the model
        conversation: List of message dictionaries with 'role' and 'content'
        LLM_parameters: Additional parameters for the API call
        tools: Tool definitions for Claude API
        tool_functions: Dict of tool functions for execution
        return_full_response: If True, returns full response dict
        
    Returns:
        str: Model response text (default)
        Dict: Full response with tool results if return_full_response=True
    """
    return call_claude_model(
        conversation=conversation,
        system_prompt=system_prompt,
        model_name='claude-sonnet-4-20250514',
        LLM_parameters=LLM_parameters,
        tools=tools,
        tool_functions=tool_functions,
        return_full_response=return_full_response
    )


def call_opus4_model(
    system_prompt: str, 
    conversation: List[Dict[str, str]], 
    LLM_parameters: Dict[str, Any] = {},
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_functions: Optional[Dict[str, Any]] = None,
    return_full_response: bool = False
) -> Union[str, Dict[str, Any]]:
    """
    Call Claude Opus 4 with optional tool support (backward compatibility wrapper).
    
    Args:
        system_prompt: System prompt for the model
        conversation: List of message dictionaries with 'role' and 'content'
        LLM_parameters: Additional parameters for the API call
        tools: Tool definitions for Claude API
        tool_functions: Dict of tool functions for execution
        return_full_response: If True, returns full response dict
        
    Returns:
        str: Model response text (default)
        Dict: Full response with tool results if return_full_response=True
    """
    return call_claude_model(
        conversation=conversation,
        system_prompt=system_prompt,
        model_name='claude-opus-4-20250423',  # Adjust model name as needed
        LLM_parameters=LLM_parameters,
        tools=tools,
        tool_functions=tool_functions,
        return_full_response=return_full_response
    )


# Example usage function
def example_tool_usage():
    """Example of how to use the enhanced Claude functions with tools"""
    
    # Define tool functions
    def add_numbers(a: float, b: float) -> float:
        """Add two numbers together"""
        return a + b
    
    def get_weather(city: str) -> str:
        """Get weather for a city (mock function)"""
        return f"The weather in {city} is sunny and 75°F"
    
    # Define tool schemas for Claude API
    tools = [
        {
            "name": "add_numbers",
            "description": "Add two numbers together",
            "input_schema": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"}
                },
                "required": ["a", "b"]
            }
        },
        {
            "name": "get_weather",
            "description": "Get weather information for a city",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Name of the city"}
                },
                "required": ["city"]
            }
        }
    ]
    
    # Map tool names to functions
    tool_functions = {
        'add_numbers': add_numbers,
        'get_weather': get_weather
    }
    
    # Example conversation
    conversation = [
        {
            "role": "user", 
            "content": "What's 15 + 27? Also, what's the weather like in Paris?"
        }
    ]
    
    # Call with tools - get full response
    result = call_claude_model(
        conversation=conversation,
        system_prompt="You are a helpful assistant with access to calculation and weather tools.",
        tools=tools,
        tool_functions=tool_functions,
        return_full_response=True
    )
    print(f"conversation: {conversation}")
    
    print("🤖 Claude Response:")
    print(result['text'])
    print("\n🔧 Tool Results:")
    for tool_result in result['tool_results']:
        print(f"  {tool_result['tool_name']}: {tool_result['result']}")
    
    # Call without tools (backward compatibility)
    simple_result = call_claude_model(
        conversation=[{"role": "user", "content": "Hello, how are you?"}],
        system_prompt="You are a friendly assistant."
    )
    
    print(f"\n💬 Simple Response: {simple_result}")


if __name__ == "__main__":
    import env_utils
    env_vars = env_utils.load_env_file("../env")
    env_utils.set_env_vars(env_vars)
    # Check for API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("❌ Please set ANTHROPIC_API_KEY environment variable")
        exit(1)
    
    example_tool_usage()