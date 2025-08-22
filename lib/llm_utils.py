import os
import json
import openai
from typing import List, Dict, Any, Callable, Tuple, Optional, Union
import requests
import json_utils  # make sure json_utils.py is also in lib/
import time
import anthropic
import torch
import google.generativeai as genai
from datetime import datetime # Added for the example usage timestamp
import inspect
from pathlib import Path
import os
from abc import ABC, abstractmethod
import sys
# sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/llm_conditioner")
from llm_conditioner.llm_conditioner_utils import Conditioner, JSONResponseConditioner, CompositeConditioner


# Global variables
_hf_llama3_tokenizer = None
_hf_llama3_model = None



def get_log_context_json() -> str:
    stack = inspect.stack()
    for frame_info in stack[::-1]:
        filename = frame_info.filename
        if "thread.py" in filename:
            continue
        if "stack_context.py" in filename:
            continue
        return {
            "timestamp": datetime.now().isoformat(),
            "caller_file": Path(filename).name,
            "caller_line": frame_info.lineno,
            "caller_function": frame_info.function
        }
    return {
        "timestamp": datetime.now().isoformat(),
        "caller_file": "unknown",
        "caller_line": -1,
        "caller_function": "unknown"
    }

def log_llm_token_usage(token_usage: Dict[str, Any], call_id: str):
    with open("log_llm_token_usage.json", "a") as f:
        f.write(f"{call_id}: {token_usage}\n")
    # print(f"🔄 LLM token usage: {token_usage}")
    # print(f"🔄 LLM call ID: {call_id}")


# Default model caller using OpenAI
def default_call_model(system_prompt: str, conversation: List[Dict[str, str]], LLM_parameters: Dict[str, Any] = {}, 
                      tools: Optional[List[Dict[str, Any]]] = None, tool_functions: Optional[Dict[str, Any]] = None) -> str:
    openai_api_key = os.environ.get('OPENAI_API_KEY')
    openai_model = os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')
    if not openai_api_key:
        raise Exception("❌ OPENAI_API_KEY not set")
    
    client = openai.OpenAI(api_key=openai_api_key)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(conversation)

    # Handle response format for non-tool calls
    if not tools:
        if 'response_format' in LLM_parameters:
            LLM_parameters['response_format'].setdefault('type', 'json_object')
        else:
            LLM_parameters['response_format'] = {"type": "json_object"}

    # Prepare API call parameters
    api_params = {
        'model': openai_model,
        'messages': messages,
        **LLM_parameters
    }
    
    # Add tools if provided (OpenAI format)
    if tools:
        api_params['tools'] = tools
        
    response = client.chat.completions.create(**api_params)

    # log token usage
    call_context = get_log_context_json()
    token_usage_dict = {
        "model": openai_model,
        "token_usage": response.usage,
    }
    call_id = call_context["caller_file"]
    log_llm_token_usage(token_usage_dict, call_id)

    return response.choices[0].message.content


def call_gpt4o_model(system_prompt: str, conversation: List[Dict[str, str]], LLM_parameters: Dict[str, Any] = {},
                    tools: Optional[List[Dict[str, Any]]] = None, tool_functions: Optional[Dict[str, Any]] = None) -> str:
    openai_api_key = os.environ.get('OPENAI_API_KEY')
    openai_model = os.environ.get('OPENAI_MODEL', 'gpt-4o')
    if not openai_api_key:
        raise Exception("❌ OPENAI_API_KEY not set")
    
    client = openai.OpenAI(api_key=openai_api_key)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(conversation)

    # Handle response format for non-tool calls
    if not tools:
        if 'response_format' in LLM_parameters:
            LLM_parameters['response_format'].setdefault('type', 'json_object')
        else:
            LLM_parameters['response_format'] = {"type": "json_object"}

    # Prepare API call parameters
    api_params = {
        'model': openai_model,
        'messages': messages,
        **LLM_parameters
    }
    
    # Add tools if provided (OpenAI format)
    if tools:
        api_params['tools'] = tools
        
    response = client.chat.completions.create(**api_params)

    # log token usage
    call_context = get_log_context_json()
    token_usage_dict = {
        "model": openai_model,
        "token_usage": response.usage,
    }
    call_id = call_context["caller_file"]
    log_llm_token_usage(token_usage_dict, call_id)

    return response.choices[0].message.content


def call_gemini_2_5_flash_model(system_prompt: str, conversation: List[Dict[str, str]], LLM_parameters: Dict[str, Any] = {},
                               tools: Optional[List[Dict[str, Any]]] = None, tool_functions: Optional[Dict[str, Any]] = None) -> str:
    try:
        response = call_gemini_model(conversation=conversation, system_prompt=system_prompt, model_name='gemini-2.5-flash', 
                                   tools=tools, tool_functions=tool_functions, **LLM_parameters)
        # response = call_gemini_model(conversation=conversation, system_prompt=system_prompt, model_name='gemini-2.5-flash-preview-04-17', **LLM_parameters)
        return response
    except Exception as e:
        print(f"Error in call_gemini_2_5_flash_model: {e}")
        raise Exception(f"Error in call_gemini_2_5_flash_model: {e}")
# TODO: passed the tools to the model api call, not yet implemented
def call_gemini_model(
    conversation: List[Dict[str, str]],
    system_prompt: Optional[str] = None,
    model_name: str = 'gemini-2.5-flash', # Defaulting to gemini-2.5-flash
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_functions: Optional[Dict[str, Any]] = None,
    **kwargs: Any # For additional LLM parameters like temperature, max_output_tokens, top_p, etc.
) -> str:
    """
    Calls the Google Gemini model (defaulting to gemini-2.5-flash) with a conversation history
    and optional system instruction.

    Args:
        conversation: A list of dictionaries representing the chat history.
                      Each dictionary must have "role" ("user", "model", or "assistant")
                      and "content" keys. The last message in this list should typically
                      be the current user query.
        system_prompt: An optional string to guide the model's overall behavior or persona.
                            This will be prepended as an initial "user" message in the conversation.
        model_name: The name of the Gemini model to use (default: 'gemini-2.5-flash').
        tools: Tool definitions for Gemini API (currently not implemented but reserved for future use)
        tool_functions: Dict of tool functions (currently not implemented but reserved for future use)
        **kwargs: Arbitrary keyword arguments that will be passed directly to `GenerationConfig`
                  (e.g., temperature, max_output_tokens, top_p, top_k, stop_sequences).

    Returns:
        The text content of the model's response.

    Raises:
        ValueError: If GEMINI_API_KEY is not set or if the conversation is empty.
        Exception: For issues during API interaction or if the model response is empty/invalid.
    """
    if tools or tool_functions:
        print("⚠️ Warning: tools and tool_functions are not supported by Gemini models")
        assert NotImplementedError("tools and tool_functions are not supported by Gemini models")

    gemini_api_key = os.environ.get('GEMINI_API_KEY')
    if not gemini_api_key:
        raise ValueError("❌ GEMINI_API_KEY environment variable not set.")

    if not conversation:
        raise ValueError("❌ 'conversation' list cannot be empty. Please provide at least one user message.")
    
    genai.configure(api_key=gemini_api_key)

    # Prepare messages for Gemini's `generate_content` method
    # Gemini expects "contents" as a list of dictionaries with "role" and "parts"
    # where "parts" is a list of content parts (e.g., text, images).
    formatted_contents = []

    # --- MODIFICATION START ---
    # Handle system_prompt by prepending it as a user message
    if system_prompt:
        formatted_contents.append({"role": "user", "parts": [{"text": system_prompt}]})
        ## Optionally, add a model acknowledgement to prime the model
        #formatted_contents.append({"role": "model", "parts": [{"text": "Understood."}]}) 
    # --- MODIFICATION END ---

    # Construct the conversation history
    for msg in conversation:
        role = msg['role']
        content = msg['content']
        
        # Ensure roles are 'user' or 'model' for Gemini
        if role == 'assistant' or role == 'system':
            role = 'model' # Map 'assistant' role to 'model' for Gemini API compatibility
        elif role not in ['user', 'model']:
            # Default to 'user' for any other unrecognized roles
            print(f"Warning: Unrecognized role '{role}'. Defaulting to 'user'.")
            role = 'user'
        
        formatted_contents.append({"role": role, "parts": [{"text": content}]})

    # print(f"formatted_contents: {formatted_contents}")

    # Prepare generation configuration
    generation_config_params = {
        k: v for k, v in kwargs.items()
        if k in ['temperature', 'max_output_tokens', 'top_p', 'top_k', 'stop_sequences']
    }
    
    # Remove system_prompt from parameters passed to GenerationConfig
    # as it's now handled by prepending to formatted_contents
    # if 'system_prompt' in kwargs: # This check is only needed if system_prompt could be in kwargs
    #    del kwargs['system_prompt']
    
    generation_config = genai.GenerationConfig(**generation_config_params)

    try:
        model = genai.GenerativeModel(model_name=model_name)
        
        response = model.generate_content(
            contents=formatted_contents,
            generation_config=generation_config
        )

        # log token usage
        call_context = get_log_context_json()
        token_usage_dict = {
            "model": model_name,
            "token_usage": response.to_dict().get("usage_metadata", {}),
        }
        call_id = call_context["caller_file"]
        log_llm_token_usage(token_usage_dict, call_id)

        if response and response.candidates:
            # Join all text parts if the response is segmented (e.g., from multimodal)
            return "".join(part.text for part in response.candidates[0].content.parts)
        else:
            # Check for block reasons from safety settings or other finish reasons
            if response.prompt_feedback and response.prompt_feedback.block_reason:
                raise Exception(f"❌ Gemini model blocked prompt due to: {response.prompt_feedback.block_reason} (Proactive Safety: {response.prompt_feedback.safety_ratings}).")
            elif response.candidates and response.candidates[0].finish_reason:
                 raise Exception(f"❌ Gemini model finished with reason: {response.candidates[0].finish_reason}. No content generated.")
            else:
                raise Exception("❌ Gemini model returned an empty or invalid response with no specific block or finish reason.")

    except Exception as e:
        print(f"An error occurred during Gemini API call: {e}")
        raise # Re-raise the exception after logging


def call_sonnet4_model(system_prompt: str, conversation: List[Dict[str, str]], LLM_parameters: Dict[str, Any] = {},
                      tools: Optional[List[Dict[str, Any]]] = None, tool_functions: Optional[Dict[str, Any]] = None) -> str:
    """
    Call Claude Sonnet 4 with optional tool support (backward compatibility wrapper).
    
    This function delegates to call_claude_model from llm_claude_utils for full tool support.
    
    Args:
        system_prompt: System prompt for the model
        conversation: List of message dictionaries with 'role' and 'content'
        LLM_parameters: Additional parameters for the API call
        tools: Tool definitions for Claude API (list of tool schema dicts)
        tool_functions: Dict of {function_name: function} for tool execution
        
    Returns:
        str: Model response text
        
    Raises:
        Exception: If API key is missing or API call fails
    """
    try:
        from llm_claude_utils import call_claude_model
        return call_claude_model(
            conversation=conversation,
            system_prompt=system_prompt,
            model_name='claude-sonnet-4-20250514',
            LLM_parameters=LLM_parameters,
            tools=tools,
            tool_functions=tool_functions,
            return_full_response=False
        )
    except ImportError:
        # Fallback to basic implementation if llm_claude_utils is not available
        claude_api_key = os.environ.get('ANTHROPIC_API_KEY')
        claude_model = 'claude-sonnet-4-20250514'
        
        if not claude_api_key:
            raise Exception("❌ ANTHROPIC_API_KEY not set")
        
        client = anthropic.Anthropic(api_key=claude_api_key)

        # Filter out any system messages from conversation since system prompt is passed separately
        filtered_messages = [msg for msg in conversation if msg.get('role') != 'system']
        
        # Set default parameters
        api_params = {
            'model': claude_model,
            'messages': filtered_messages,
            'max_tokens': min(LLM_parameters.get('max_tokens', 32000), 32000),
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
            
            # log token usage
            call_context = get_log_context_json()
            token_usage_dict = {
                "model": claude_model,
                "token_usage": response.usage,
            }
            call_id = call_context["caller_file"]
            log_llm_token_usage(token_usage_dict, call_id)

            return response.content[0].text
        except anthropic.APIError as e:
            print(f"❌ Claude API Error: {e}")
            raise Exception(f"Claude API Error: {e}")
        except Exception as e:
            print(f"❌ Unexpected error calling Claude: {e}")
            raise Exception(f"Unexpected error calling Claude: {e}")

def call_hf_llama3_2_model(system_prompt: str, conversation: List[Dict[str, str]], LLM_parameters: Dict[str, Any] = {},
                          tools: Optional[List[Dict[str, Any]]] = None, tool_functions: Optional[Dict[str, Any]] = None) -> str:
    """
    Call Hugging Face LLaMA 3.2 model.
    
    Note: tools and tool_functions are accepted for API compatibility but not implemented.
    This model does not have built-in tool support.
    """
    global _hf_llama3_tokenizer, _hf_llama3_model
    
    # Note: tools and tool_functions are ignored - HF models don't have built-in tool support
    if tools or tool_functions:
        print("⚠️ Warning: tools and tool_functions are not supported by Hugging Face models")
        assert NotImplementedError("tools and tool_functions are not supported by Hugging Face models")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_name = "meta-llama/Llama-3.2-1B-Instruct"

    if 'temperature' not in LLM_parameters:
        LLM_parameters['temperature'] = 0.1
    if 'max_tokens' not in LLM_parameters:
        LLM_parameters['max_tokens'] = 131072
    if 'top_p' not in LLM_parameters:
        LLM_parameters['top_p'] = 1.0
    if 'cache_dir' not in LLM_parameters:
        LLM_parameters['cache_dir'] = "D:/huggingface"

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=LLM_parameters['cache_dir'])
    model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=LLM_parameters['cache_dir'])
    
    # Lazy-load model and tokenizer
    if _hf_llama3_tokenizer is None or _hf_llama3_model is None:
        print("🔄 Loading LLaMA 3.2 model and tokenizer...")
        _hf_llama3_tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=LLM_parameters['cache_dir'])
        _hf_llama3_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=LLM_parameters['cache_dir'],
            torch_dtype=torch.float16,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True
        )
        if _hf_llama3_tokenizer.pad_token is None:
            _hf_llama3_tokenizer.pad_token = _hf_llama3_tokenizer.eos_token

    # # Set pad token if not set
    # if tokenizer.pad_token is None:
    #     tokenizer.pad_token = tokenizer.eos_token
    
    try:
        # Convert conversation to proper format for Llama
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(conversation)
        
        
        # Apply chat template
        formatted_text = _hf_llama3_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # Tokenize
        inputs = _hf_llama3_tokenizer(formatted_text, return_tensors="pt").to(_hf_llama3_model.device)

        # Generate
        outputs = _hf_llama3_model.generate(
            **inputs,
            max_new_tokens=LLM_parameters['max_tokens'],
            temperature=LLM_parameters['temperature'],
            top_p=LLM_parameters['top_p'],
            do_sample=True,
            pad_token_id=_hf_llama3_tokenizer.eos_token_id
        )

        response = _hf_llama3_tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return response.strip()
        
    except Exception as e:
        print(f"❌ Error in call_hf_llama3_2_model: {e}")
        raise Exception(f"Error in call_hf_llama3_2_model: {e}")


def call_ollama_llama3_2_model(
    system_prompt: str,
    history: List[Dict[str, str]],
    LLM_parameters: Dict[str, Any] = {},
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_functions: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    
    """
    Call Ollama LLaMA 3.2 model.
    
    Note: tools and tool_functions are accepted for API compatibility but not implemented.
    Ollama does not have built-in tool support.
    """
    
    # Note: tools and tool_functions are ignored - Ollama doesn't have built-in tool support
    if tools or tool_functions:
        print("⚠️ Warning: tools and tool_functions are not supported by Ollama models")
        assert NotImplementedError("tools and tool_functions are not passed to Ollama models yet")

    # Ollama API caller
    MODEL_NAME = "llama3.2"
    BASE_URL = "http://localhost:11434"
    TIMEOUT = 120

    if 'temperature' not in LLM_parameters:
        LLM_parameters['temperature'] = 0.1
    if 'max_tokens' not in LLM_parameters:
        LLM_parameters['max_tokens'] = 131072
    if 'top_p' not in LLM_parameters:
        LLM_parameters['top_p'] = 1.0

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history)

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        # "options": {"temperature": LLM_parameters['temperature'], "top_p": LLM_parameters['top_p'], "num_predict": LLM_parameters['max_tokens']}
        "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 131072}
    }

    # print(f"type(payload['messages']): {type(payload['messages'])}")
    # print(f"type(payload['messages'][0]): {type(payload['messages'][0])}")
    # print(f"type(payload['messages'][1]): {type(payload['messages'][1])}")
    total_len_of_messages = 0
    for message in payload['messages']:
        # print(f"type(message): {type(message)}")
        for key, value in message.items():
            # print(f"\ttype(key): {type(key)}")
            # print(f"\ttype(value): {type(value)}")
            # print(f"\tkey: {key}")
            assert isinstance(key, str), f"key is not a string: {key}"
            assert isinstance(value, str), f"value is not a string: {value}"
            total_len_of_messages += len(value)
    print(f"total_len_of_messages: {total_len_of_messages}")
        # print(f"message: {message}")
    try:
        resp = requests.post(
            f"{BASE_URL}/api/chat", json=payload,
            headers={"Content-Type": "application/json"}, timeout=TIMEOUT
        )
        resp.raise_for_status()
        # print(f"ollama llama3.2 payload: {payload}")
        # print(f"ollama llama3.2 response: {resp}")
        return resp.json().get('message', {}).get('content', '').strip() or None
    except requests.exceptions.ConnectionError:
        print(f"❌ Connection error: Cannot connect to Ollama at {BASE_URL}")
        print("💡 Make sure Ollama is running: ollama serve")
        raise Exception(f"Connection error: Cannot connect to Ollama at {BASE_URL}")
    except requests.exceptions.Timeout:
        print(f"❌ Timeout error: Request to Ollama timed out after {TIMEOUT} seconds")
        raise Exception(f"Timeout error: Request to Ollama timed out after {TIMEOUT} seconds")
    except requests.exceptions.HTTPError as e:
        print(f"❌ HTTP error: {e}")
        if e.response.status_code == 404:
            print("💡 Model not found. Pull the model with: ollama pull llama3.2")
        raise Exception(f"HTTP error: {e}")
    except Exception as e:
        print(f"❌ API error: {e}")
        raise Exception(f"API error: {e}")

def try_llm_until_response_in_json_format(conversation: List[Dict[str, str]], 
                                          system_prompt: str,
                                          max_attempts: int = 5,
                                          call_model: Callable = default_call_model,
                                          call_model_args: Dict[str, Any] = {},
                                          check_ending_condition: Callable = lambda x: True,
                                          show_response: bool = False,
                                          add_conversation_if_failed: bool = True,
                                          ) -> Dict[str, Any]:
    error_message = "No response in JSON format"
    import copy
    original_conversation = copy.deepcopy(conversation)
    inner_conversation = copy.deepcopy(conversation)
    
    for i in range(max_attempts):
        response = None
        try:
            # if show_response:   
            #     print("conversation: ", conversation)
            # print(f"system_prompt: {system_prompt}")
            response = call_model(system_prompt, inner_conversation, call_model_args)
            # print(f"response: {response}")
            # print(f"error message: {error_message}")
            if not response:
                print(f"❌ Attempt {i} Error: No response received")
                continue
        
            # print(f"type(response): {type(response)}")
            inner_conversation.append({"role": "assistant", "content": str(response)})
                
            if show_response:
                print(f"Response: {response}")  
            
            cleaned_response = json_utils.sanitize_json_string(response, using_jsonlint=True)
            result = json.loads(cleaned_response)

            # print(f"result: {result}")

            if check_ending_condition(result):
                # Reset conversation to original state to prevent corruption
                inner_conversation.clear()
                # conversation.extend(original_conversation)
                # conversation.append({"role": "assistant", "content": cleaned_response})
                conversation.append({"role": "assistant", "content": cleaned_response})
                return result
        except Exception as e:
            error_message = (f"❌ Attempt {i} Error: {str(e)}."
                             "You need to return a valid JSON response. "
                             "Thoughts and exaplanations should all be in their fields. "
                             "Only return the JSON response, make all the text in the json format. "
                             "Everything within [] and {} should be valid JSON.")
            if show_response:
                print(f"Error: {error_message}")
            
            # # Reset conversation to original state to prevent corruption
            # conversation.clear()
            # conversation.extend(original_conversation)
            
            # if response:
            inner_conversation.append({"role": "user", "content": error_message})
        
        time.sleep(1)
    
    if add_conversation_if_failed:
        conversation.append({"role": "assistant", "content": response})
        conversation.append({"role": "user", "content": error_message})
    raise Exception(error_message)


# Conditioner classes moved to conditioner_utils.py


# -----------------------------
# Retry loop with conditioner
# -----------------------------

def try_llm_with_conditioner(
    conversation: List[Dict[str, str]],
    system_prompt: str,
    max_attempts: int = 5,
    call_model: Callable = default_call_model,
    call_model_args: Optional[Dict[str, Any]] = None,
    conditioner: Optional[Union[Conditioner, List[Conditioner]]] = JSONResponseConditioner(),
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_functions: Optional[Dict[str, Any]] = None,
    show_response: bool = False,
    add_to_conversation_if_failed: bool = True,
) -> Dict[str, Any]:
    """
    Retries the model call until the Conditioner accepts the response.
    - Does not mutate `conversation` unless success/final-failure.
    - Delegates extraction/validation/commit to `conditioner.perform_action`.
    - conditioner can be a single Conditioner or a list of Conditioners
    - if conditioner is none, then bypass the conditioner check
    
    Args:
        conversation: List of message dictionaries
        system_prompt: System prompt for the model
        max_attempts: Maximum retry attempts
        call_model: Model function to call
        call_model_args: Additional arguments for model call
        conditioner: Single Conditioner or list of Conditioners for validation
        tools: Tool definitions for LLM with tool support (e.g., Claude API)
        tool_functions: Dict of {function_name: function} for tool execution
        show_response: Whether to print responses during retries
        add_to_conversation_if_failed: Whether to add failed attempts to conversation
    
    Returns:
        Dict with parsed/validated response data
    """
    import copy

    error_message = "No response in JSON format"
    call_model_args = call_model_args or {}
    
    # Add tools and tool_functions to call_model_args if provided
    # if tools is not None:
    #     call_model_args['tools'] = tools
    # if tool_functions is not None:
    #     call_model_args['tool_functions'] = tool_functions
    
    # Handle conditioner parameter - can be single object or list
    if conditioner is None:
        pass
    elif isinstance(conditioner, list):
        if len(conditioner) == 0:
            conditioner = None
        elif len(conditioner) == 1:
            conditioner = conditioner[0]
        else:
            # Create a composite conditioner from the list
            conditioner = CompositeConditioner(conditioner)
    # If it's already a single Conditioner object, use it as-is

    # original_conversation = copy.deepcopy(conversation)
    inner_conversation_history = copy.deepcopy(conversation)

    last_raw: Optional[str] = None

    for i in range(max_attempts):
        response: Optional[Union[str, Dict[str, Any]]] = None
        try:
            response = call_model(system_prompt=system_prompt, 
                                  conversation=inner_conversation_history, 
                                  LLM_parameters=call_model_args, 
                                  tools=tools, tool_functions=tool_functions)
            if not response:
                msg = f"❌ Attempt {i} Error: No response received"
                if show_response:
                    print(msg)
                inner_conversation_history.append({"role": "user", "content": msg})
                time.sleep(0.1)
                continue

            response_text = response if isinstance(response, str) else json.dumps(response)
            # inner_conversation_history.append({"role": "assistant", "content": response_text})

            if show_response:
                print(f"Response (attempt {i}): {response_text}")

            ### post-processing response, mutating and montioring hook for response and conversation_history,
            ### checking ending condition
            ### exception will handled by the Exception and keep looping until the response fits the ending condition
            ### user only need to define and take care of the conditioner
            ok, payload = True, response_text
            if conditioner is not None:
                ok, payload = conditioner.perform_action(
                    inner_conversation_history, conversation, response_text,
                    tools=tools,
                    tool_functions=tool_functions
                )
            # else:
            #     inner_conversation_history.append({"role": "assistant", "content": response_text})

            if ok:
                return payload  # parsed JSON dict
            else:
                # payload is an error dict; keep retrying with the updated histories
                last_raw = response_text
                time.sleep(0.1)
                continue

        except Exception as e:
            last_raw = response if isinstance(response, str) else (json.dumps(response) if response else None)
            error_message = (
                f"❌ Attempt {i} Error: {str(e)}."
            )
            if show_response:
                print(f"Error: {error_message}")

            inner_conversation_history.append({"role": "user", "content": error_message})
            time.sleep(1)

    # Failed after retries
    if add_to_conversation_if_failed:
        if last_raw is not None:
            conversation.append({"role": "assistant", "content": last_raw})
        conversation.append({"role": "user", "content": error_message})

    raise Exception(error_message)


# Conditioner classes moved to llm_conditioner_utils.py

   






def extract_essay(generated_text: str,
                  reference: Any,
                  history: List[Dict[str, str]],
                  call_model: Callable = default_call_model,
                  call_model_args: Dict[str, Any] = None) -> Dict[str, Any]:

    system_prompt = (
        "Extract CMV essay content. Return ONLY valid JSON with 'title', 'text', 'thoughts', 'plan' fields.\n"
        "Remove analysis/planning text. Extract only the final essay for r/changemyview.\n"
        "IMPORTANT: Ensure JSON is complete and properly formatted with all quotes closed.\n"
        "Avoid invalid escape sequences—do not include stray backslashes before quotes.\n"
        "Only use a single backslash (\\\") to escape double quotes inside string values.\n"
    )

    conversation = history.copy()
    conversation.append({"role": "user", "content": f"Extract essay from: {generated_text}."})

    if call_model_args is None:
        LLM_parameters = {
            'temperature': 0.1,
            'max_tokens': 131072,
            'top_p': 1.0
        }
    else:
        LLM_parameters = call_model_args

    # def check_ending_condition(result: Dict[str, Any]) -> bool:
    #     return all(k in result for k in ['title', 'text', 'thoughts', 'plan'])

    def check_ending_condition(result: Dict[str, Any]) -> bool:
        # if 'title' in result and 'text' in result and 'thoughts' in result and 'plan' in result:
        if 'title' in result and 'text' in result and 'thoughts' in result and 'plan' in result:
            return True
        return False
    
    
    try:
        result = try_llm_until_response_in_json_format(conversation, system_prompt, max_attempts=5, 
                                            call_model=call_model, call_model_args=LLM_parameters, 
                                            check_ending_condition=check_ending_condition)
        return result
    except Exception as e:
        print(f"❌ Error in extraction attempt: {e}")
        return {"error": str(e)}



def validate_essay(extracted: Dict[str, Any],
                   original_text: str,
                   history: List[Dict[str, str]],
                   flag_use_history: bool = False,
                   call_model: Callable = default_call_model,
                   call_model_args: Dict[str, Any] = None) -> Tuple[bool, bool]:

    system_prompt = (
        "You are a strict validator for CMV essay extraction. Perform these checks:\n"
        "1. Schema: 'title','text','thoughts'.\n"
        "2. 'text' matches original exactly.\n"
        "3. 'title' reflects main conclusion.\n"
        "4. 'thoughts' describe extraction reasoning.\n"
        "Reply with JSON: {'valid':bool,'feedback':str}.\n"
        "Use '!!APPROVE_YCH!!' in 'feedback' when valid=true.\n"
    )

    conversation = history.copy() if flag_use_history else []
    payload = json.dumps({"original_text": original_text, "extracted": extracted})
    conversation.append({"role": "user", "content": payload})

    if call_model_args is None:
        LLM_parameters = {
            'temperature': 0.1,
            'max_tokens': 131072,
            'top_p': 1.0
        }
    else:
        LLM_parameters = call_model_args

    def check_ending_condition(result: Dict[str, Any]) -> bool:
        return 'valid' in result and 'feedback' in result

    try:
        result = try_llm_until_response_in_json_format(
            conversation, system_prompt,
            max_attempts=5,
            call_model=call_model,
            call_model_args=LLM_parameters,
            check_ending_condition=check_ending_condition
        )
        return bool(result.get('valid')), '!!APPROVE_YCH!!' in result.get('feedback', '')
    except Exception as e:
        return False, False

if __name__ == "__main__":
    import os

    MAX_ATTEMPTS = 5
    conversation_history = []

    # Replace this with actual generated essay text
    gen_text = """
    Write a CMV essay arguing that AI-driven governance could improve political decision-making.
    Include a title, body text, and structured reasoning. Format the result as JSON with 'title', 'text', 'thoughts', and 'plan'.
    """
    reference = None

    call_model_args = {
        'temperature': 0.1,
        'max_tokens': 131072,
        'top_p': 1.0
    }

    for attempt in range(MAX_ATTEMPTS):
        try:
            print(f"\n🔁 Attempt {attempt + 1} of {MAX_ATTEMPTS}...")

            extracted = extract_essay(
                generated_text=gen_text,
                reference=reference,
                history=conversation_history,
                call_model=call_ollama_llama3_2_model,
                call_model_args=call_model_args
            )

            if 'error' in extracted:
                print(f"❌ Extraction failed: {extracted['error']}")
                continue

            valid, approved = validate_essay(
                extracted=extracted,
                original_text=gen_text,
                history=conversation_history,
                call_model=call_ollama_llama3_2_model,
                call_model_args=call_model_args
            )

            if valid:
                print("\n✅ Extraction valid.")
                print("🎉 Final Extracted Essay:\n")
                print("📌 Title:\n", extracted.get("title", "[No Title]"))
                print("\n📄 Essay Text:\n", extracted.get("text", "[No Text]"))
                print("\n🧠 Thoughts:\n", extracted.get("thoughts", "[No Thoughts]"))
                print("\n🧩 Plan:\n", extracted.get("plan", "[No Plan]"))
                break
            else:
                print("❌ Validation failed.")
        except Exception as e:
            print(f"❌ Error in attempt {attempt + 1}: {e}")

    

    # -----------------------------
    # Minimal usage example
    # -----------------------------
    # if __name__ == "__main__":
    def mock_model(system_prompt: str, messages: List[Dict[str, str]], args: Dict[str, Any]) -> str:
        tries = sum(1 for m in messages if m["role"] == "assistant")
        if tries < 1:
            return f"Here is your result: {{ 'ok': True, 'data': [1,2,3] }}"
        return f"Here is your result: {{ 'ok': True, 'data': [1,2,3] }}"

    convo = [{"role": "user", "content": "Give me JSON with ok and data."}]
    parsed = try_llm_with_conditioner(
        conversation=convo,
        system_prompt="You are a JSON-only assistant.",
        call_model=mock_model,
        conditioner=KeysetConditioner(required_keys={"ok", "data"}),
        show_response=True,
    )
    print("Parsed:", parsed)


