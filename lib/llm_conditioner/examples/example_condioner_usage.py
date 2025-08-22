import json
import copy
from typing import List, Dict, Any, Optional, Tuple, Callable, Union

import sys
sys.path.append("../")
sys.path.append("../../")
import env_utils 
import llm_utils
from llm_utils import *
from llm_utils import try_llm_with_conditioner
from llm_conditioner_utils import (
    Conditioner, JSONResponseConditioner, CompositeConditioner, 
    LLMJudgeConditioner, JSONFormatChecker, KeysetConditioner, default_condition_func
)



# Conditioner classes moved to llm_conditioner_utils.py


# call_llm_with_checkers removed - use try_llm_with_conditioner directly instead


# Helper functions moved to llm_conditioner_utils.py


def callLLM(chat_history: Optional[List[Dict[str, str]]], 
           system_prompt: Optional[str], 
           user_prompt: str,
           llm_model: Callable,
           response_format: Optional[Dict[str, Any]] = None,
           LLM_parameter: Optional[Dict[str, Any]] = None,
           checker_system_prompt: Optional[str] = None,
           checker_user_prompt: Optional[str] = None,
           flag_check_response: bool = False,
           checker_fulfill_condition: Optional[Callable] = None,
           checker_max_trial: int = 3,
           flag_check_response_format: bool = False,
           json_parsing_max_trial: int = 3,
           add_all_internal_conversation_back: bool = False) -> Dict[str, Any]:
    """
    DEPRECATED: Use call_llm_with_checkers instead.
    
    This function maintains backward compatibility by converting old parameters
    to the new conditioner-based approach.
    """
    # Build conditioners based on flags
    conditioners = []
    
    # Add JSON format checker if requested
    if flag_check_response_format:
        required_keys = None
        if response_format and isinstance(response_format, dict):
            required_keys = set(response_format.keys())
        
        json_checker = JSONFormatChecker(
            response_format=response_format,
            required_keys=required_keys,
            append_on_success=False
        )
        conditioners.append(json_checker)
    
    # Add response quality checker if requested
    if flag_check_response:
        llm_judge = LLMJudgeConditioner(
            checker_system_prompt=checker_system_prompt,
            checker_user_prompt=checker_user_prompt,
            checker_fulfill_condition=checker_fulfill_condition,
            checker_max_trial=checker_max_trial,
            llm_model=llm_model,
            llm_parameters=LLM_parameter,
            append_on_success=False
        )
        conditioners.append(llm_judge)
    
    # Determine max attempts
    max_attempts = max(
        checker_max_trial if flag_check_response else 1,
        json_parsing_max_trial if flag_check_response_format else 1
    )
    
    # Build conversation for the LLM call
    conversation = []
    if system_prompt:
        conversation.append({"role": "system", "content": system_prompt})
    conversation.append({"role": "user", "content": user_prompt})
    
    # If no conditioner provided, use default JSON conditioner
    if not conditioners:
        conditioners = [JSONResponseConditioner(append_on_success=not add_all_internal_conversation_back)]
    
    # Use try_llm_with_conditioner directly
    try:
        result = try_llm_with_conditioner(
            conversation=conversation,
            system_prompt=None,  # Already added to conversation
            max_attempts=max_attempts,
            call_model=llm_model,
            call_model_args=LLM_parameter,
            conditioner=conditioners if len(conditioners) > 1 else conditioners[0],
            tools=None,  # Not supported in legacy function
            tool_functions=None,  # Not supported in legacy function
            show_response=False,
            add_to_conversation_if_failed=True
        )
        
        # Handle conversation history updates for backward compatibility
        if chat_history is not None:
            if add_all_internal_conversation_back:
                # Add entire internal conversation
                chat_history.extend(conversation)
            else:
                # Add only the main user prompt and final response
                chat_history.append({"role": "user", "content": user_prompt})
                if isinstance(result, dict) and 'response' in result:
                    chat_history.append({"role": "assistant", "content": result['response']})
                else:
                    chat_history.append({"role": "assistant", "content": json.dumps(result)})
        
        # Format return value to match original interface
        return {
            'response': result.get('response', json.dumps(result)) if isinstance(result, dict) else str(result),
            'json_parsed': result if isinstance(result, dict) else None,
            'json_parsing_success': isinstance(result, dict),
            'inner_chat_history': conversation,
            'final_chat_history': chat_history
        }
        
    except Exception as e:
        # Return error state matching original interface
        return {
            'response': str(e),
            'json_parsed': None,
            'json_parsing_success': False,
            'inner_chat_history': conversation,
            'final_chat_history': chat_history
        }


# Example usage
if __name__ == "__main__":
    env_vars = env_utils.load_env_file("../../../env")
    env_utils.set_env_vars(env_vars)
    
    print("Testing new simplified API...")
    model = llm_utils.call_gpt4o_model

#   1. JSONFormatChecker: Validates specific required keys and response format
#   2. JSONResponseConditioner: Basic JSON validation
#   3. KeysetConditioner: Ensures required keys are present
    
    # Example 1: Simple JSON format checking using try_llm_with_conditioner
    print("\n1. Testing with JSON format checker:")
    json_checker = JSONFormatChecker(
        required_keys={'status', 'message'},
        response_format={'status': 'string', 'message': 'string'}
    )
    
    conversation1 = [
        {"role": "system", "content": "You are a helpful assistant. Respond in JSON format."},
        {"role": "user", "content": "Hello! Respond with JSON containing 'status' and 'message'."}
    ]
    
    result1 = try_llm_with_conditioner(
        conversation=conversation1,
        system_prompt=None,
        max_attempts=5,
        call_model=model,
        call_model_args={'temperature': 0, 'max_tokens': 1000, 'response_format': {"type": "json_object"}},
        conditioner=json_checker,
        show_response=True
    )
    print("Response:", result1)
    
    # Example 2: Simple JSON response validation (no quality checking)
    print("\n2. Testing with simple JSON response conditioner:")
    simple_json_checker = JSONResponseConditioner()
    
    conversation2 = [
        {"role": "system", "content": "You are a helpful assistant. Respond in JSON format."},
        {"role": "user", "content": "Explain what Python is in one sentence. Use JSON format with 'explanation' field."}
    ]
    
    result2 = try_llm_with_conditioner(
        conversation=conversation2,
        system_prompt=None,
        max_attempts=5,
        call_model=model,
        call_model_args={'temperature': 0, 'max_tokens': 1000, 'response_format': {"type": "json_object"}},
        conditioner=simple_json_checker,
        show_response=True
    )
    print("Response:", result2)
    
    # Example 3: Required keys validation
    print("\n3. Testing with required keys validation:")
    keyset_checker = KeysetConditioner(required_keys={'explanation', 'code', 'output'})
    
    conversation3 = [
        {"role": "system", "content": "Provide code examples in JSON format."},
        {"role": "user", "content": "Show me a Python hello world example with explanation, code, and expected output. Use JSON format."}
    ]
    
    result3 = try_llm_with_conditioner(
        conversation=conversation3,
        system_prompt=None,
        max_attempts=5,
        call_model=model,
        call_model_args={'temperature': 0, 'max_tokens': 1000, 'response_format': {"type": "json_object"}},
        conditioner=keyset_checker,
        show_response=True
    )
    print("Response:", result3)
    
    # Example 4: Response quality checking with LLM judge
    print("\n4. Testing with LLM judge conditioner:")
    llm_judge = LLMJudgeConditioner(
        checker_system_prompt="You are an evaluator. Review the response and say 'APPROVED' if it's helpful and complete, or 'REJECTED' with reasons if not. Respond in JSON format.",
        checker_user_prompt="Does this response properly explain what Python is? Reply with APPROVED or REJECTED.",
        checker_fulfill_condition=default_condition_func,
        llm_model=model,
        llm_parameters={'temperature': 0, 'max_tokens': 100}
    )
    
    conversation4 = [
        {"role": "system", "content": "You are a helpful assistant. Respond in JSON format."},
        {"role": "user", "content": "Explain what Python is in one sentence."}
    ]
    
    try:
        result4 = try_llm_with_conditioner(
            conversation=conversation4,
            system_prompt=None,
            max_attempts=3,
            call_model=model,
            call_model_args={'temperature': 0, 'max_tokens': 200},
            conditioner=llm_judge,
            show_response=True
        )
    except Exception as e:
        print(f"Error: {e}")
        result4 = None
    print("Response:", result4)
    print(f"Conversation: {conversation4}")
    
    # Example 5: Composite conditioner with retry loop demonstration
    print("\n5. Testing composite conditioner with retry loop:")
    
    # Create multiple conditioners to compose together
    format_checker = JSONFormatChecker(
        required_keys={'answer', 'calculation'},
        response_format={'answer': 'number', 'calculation': 'string'}
    )
    keyset_checker = KeysetConditioner(required_keys={'answer', 'calculation'})
    
    # Create composite conditioner that runs both checks
    composite_conditioner = CompositeConditioner([format_checker, keyset_checker])
    
    conversation5 = [
        {"role": "system", "content": "You are a helpful assistant. Always respond in JSON format."},
        {"role": "user", "content": "What is 2+2? Reply with JSON containing 'answer' (number) and 'calculation' (string showing the work)."}
    ]
    
    result5 = try_llm_with_conditioner(
        conversation=conversation5,
        system_prompt=None,
        max_attempts=5,  # Demonstrate retry loop
        call_model=model,
        call_model_args={'temperature': 0, 'max_tokens': 200, 'response_format': {"type": "json_object"}},
        conditioner=composite_conditioner,
        show_response=True,
        add_to_conversation_if_failed=True  # Add failed attempts to conversation for context
    )
    print("Final Response:", result5)

    #TODO: call claude model with Tool usage, not checked yet
    model_claude = llm_utils.call_gpt4o_model
