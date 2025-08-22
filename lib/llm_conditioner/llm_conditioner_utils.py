#!/usr/bin/env python3
"""
Conditioner Utilities for LLM Response Validation and Processing

This module contains all conditioner classes for validating and processing LLM responses
through a modular checker system. Conditioners can be used individually or composed
together for complex validation workflows.
"""

import json
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Callable, Tuple, Optional, Union
import sys
sys.path.append("../")
import json_utils


# ---------------------------------------------
# Base Conditioner Interface
# ---------------------------------------------

class Conditioner(ABC):
    """
    Abstract base class for LLM response validation and processing.
    
    Each conditioner implements two main methods:
    1. check_ending_condition: Validates if the response meets criteria
    2. perform_action: Processes the response and handles conversation updates
    """
    
    def __init__(self, append_on_success: bool = True):
        """
        Initialize base conditioner.
        
        Args:
            append_on_success: Whether to append successful responses to conversation
        """
        self.append_on_success = append_on_success
    
    def get_name(self) -> str:
        """
        Get the name of this conditioner.
        
        Returns:
            str: Name of the conditioner (defaults to class name)
        """
        return self.__class__.__name__

    @abstractmethod
    def check_ending_condition(
        self,
        inner_conversation_history: List[Dict[str, str]],
        outside_conversation_history: List[Dict[str, str]],
        parsed_json: Dict[str, Any],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_functions: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Check if the response meets validation criteria.
        
        Args:
            inner_conversation_history: Internal conversation during retries
            outside_conversation_history: External conversation to update
            parsed_json: Parsed JSON response (if applicable)
            
        Returns:
            Tuple[bool, str]: (success, message) - True if valid, error message if not
        """
        ...

    @abstractmethod
    def perform_action(
        self,
        inner_conversation_history: List[Dict[str, str]],
        outside_conversation_history: List[Dict[str, str]],
        response_text: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_functions: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Process the response and perform validation/extraction actions.
        response_text is not in either inner_conversation_history or outside_conversation_history.
        
        Args:
            inner_conversation_history: Internal conversation during retries
            outside_conversation_history: External conversation to update  
            response_text: Raw response text from LLM
            
        Returns:
            Tuple[bool, Dict]: (success, result_data) - True with data if valid, 
                              False with error info if invalid
        """
        ...


# ---------------------------------------------
# JSON Response Conditioner
# ---------------------------------------------

class JSONResponseConditioner(Conditioner):
    """
    Default conditioner for JSON response validation and processing.
    
    Features:
    - Extracts and validates JSON from response text
    - Sanitizes JSON strings using json_utils
    - Appends successful responses to conversation
    - Handles JSON parsing errors gracefully
    """

    def __init__(self, *, append_on_success: bool = True) -> None:
        """
        Initialize JSON response conditioner.
        
        Args:
            append_on_success: Whether to append successful responses to conversation
        """
        super().__init__(append_on_success=append_on_success)

    def check_ending_condition(
        self,
        inner_conversation_history: List[Dict[str, str]],
        outside_conversation_history: List[Dict[str, str]],
        parsed_json: Dict[str, Any],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_functions: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Default validation - accepts any valid JSON.
        
        Override this method in subclasses for custom validation logic.
        """
        try:
            # Accept anything by default
            return True, ""
        except Exception as e:
            # Fail closed on exceptions
            return False, f"check_ending_condition exception: {e}"

    def perform_action(
        self,
        internal_conversation_history: List[Dict[str, str]],
        external_conversation_history: List[Dict[str, str]],
        response_text: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_functions: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Extract and validate JSON from response text.
        
        Process:
        1. Sanitize JSON string using json_utils
        2. Parse JSON and validate structure
        3. Check ending condition with parsed JSON
        4. Append to conversation if successful
        
        Raises:
            Exception: If JSON parsing fails with detailed error message
        """
        try:
            # Extract and parse JSON
            cleaned_response = json_utils.sanitize_json_string(response_text, using_jsonlint=True)
            result: Dict[str, Any] = json.loads(cleaned_response)

            # Validate with ending condition
            ok, msg = self.check_ending_condition(
                internal_conversation_history, external_conversation_history, result,
                tools=tools,
                tool_functions=tool_functions
            )

            if ok:
                # Success - append to conversation if requested
                if self.append_on_success:
                    external_conversation_history.append(
                        {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}
                    )
                return True, result
            else:
                # Validation failed - add feedback for retry
                internal_conversation_history.append(
                    {"role": "user", "content": msg or "Ending condition failed."}
                )
                return False, {"error": msg or "Ending condition failed."}

        except Exception as e:
            # JSON parsing or validation error
            raise Exception(
                f"{e}"
                " You need to return a valid JSON response. "
                # "Thoughts and explanations should be in their fields. "
                "Only return the JSON object; use double quotes; no trailing commas."
            )

        finally:
            # Optional: Add debugging/logging hook
            pass


# ---------------------------------------------
# Keyset Conditioner
# ---------------------------------------------

class KeysetConditioner(JSONResponseConditioner):
    """
    JSON conditioner that validates required keys are present.
    
    Extends JSONResponseConditioner with key validation logic.
    Perfect for ensuring structured responses contain expected fields.
    """
    
    def __init__(self, required_keys: Optional[set[str]] = None, append_on_success: bool = True, **kw: Any) -> None:
        """
        Initialize keyset conditioner.
        
        Args:
            required_keys: Set of required keys that must be present in JSON
            append_on_success: Whether to append successful responses to conversation
            **kw: Additional arguments passed to JSONResponseConditioner
        """
        super().__init__(append_on_success=append_on_success, **kw)
        self.required_keys = required_keys or set()

    def check_ending_condition(
        self,
        inner_conversation_history: List[Dict[str, str]],
        outside_conversation_history: List[Dict[str, str]],
        parsed_json: Dict[str, Any],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_functions: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Validate that all required keys are present in the JSON response.
        
        Returns:
            Tuple[bool, str]: (True, "") if all keys present, 
                             (False, error_message) if keys missing
        """
        try:
            missing = [k for k in self.required_keys if k not in parsed_json]
            if missing:
                return False, f"Missing required keys: {missing}"
            return True, ""
        except Exception as e:
            return False, f"check_ending_condition exception: {e}"


# ---------------------------------------------
# LLM Judge Conditioner
# ---------------------------------------------

class LLMJudgeConditioner(Conditioner):
    """
    Conditioner that uses another LLM as a judge to evaluate response quality.
    
    Features:
    - Uses a separate LLM call to evaluate response quality
    - Configurable evaluation criteria and prompts
    - Retry logic with feedback for improvement
    - Flexible condition checking functions
    """
    
    def __init__(self, 
                 checker_system_prompt: Optional[str] = None,
                 checker_user_prompt: Optional[str] = None, 
                 checker_fulfill_condition: Optional[Callable] = None,
                 checker_max_trial: int = 3,
                 llm_model: Optional[Callable] = None,
                 llm_parameters: Optional[Dict[str, Any]] = None,
                 append_on_success: bool = True):
        """
        Initialize response quality checker.
        
        Args:
            checker_system_prompt: System prompt for the evaluation LLM
            checker_user_prompt: User prompt template for evaluation
            checker_fulfill_condition: Function to check if evaluation is positive
            checker_max_trial: Maximum number of retries for checking
            llm_model: LLM model function to use for evaluation
            llm_parameters: Parameters for the evaluation LLM
            append_on_success: Whether to append successful responses
        """
        super().__init__(append_on_success=append_on_success)
        self.checker_system_prompt = checker_system_prompt or (
            "You are a response evaluator. Say APPROVED if the response is good, "
            "otherwise say REJECTED."
        )
        self.checker_user_prompt = checker_user_prompt or "Evaluate this response"
        self.checker_fulfill_condition = checker_fulfill_condition or self._default_condition
        self.checker_max_trial = checker_max_trial
        self.llm_model = llm_model
        self.llm_parameters = llm_parameters or {}
        self.current_trial = 0
    
    def _default_condition(self, judge_response: str, original_response: str) -> bool:
        """
        Default condition checker - looks for positive evaluation keywords.
        
        Args:
            judge_response: Response from the evaluation LLM
            original_response: Original response being evaluated
            
        Returns:
            bool: True if evaluation is positive, False otherwise
        """
        positive_words = ['good', 'correct', 'valid', 'acceptable', 'yes', 'approved', 'satisfactory']
        return any(word in judge_response.lower() for word in positive_words)
    
    def check_ending_condition(self,
                              inner_conversation_history: List[Dict[str, str]],
                              outside_conversation_history: List[Dict[str, str]], 
                              parsed_json: Dict[str, Any],
                              tools: Optional[List[Dict[str, Any]]] = None,
                              tool_functions: Optional[Dict[str, Any]] = None,
                              ) -> Tuple[bool, str]:
        """
        Evaluate response quality using the configured LLM judge.
        
        Process:
        1. Extract the last assistant response from conversation
        2. Create evaluation prompt for judge LLM
        3. Call judge LLM to evaluate response quality
        4. Check if evaluation meets success criteria
        5. Return result with feedback for improvement if needed
        """
        try:
            # Get the last assistant response to evaluate
            last_response = parsed_json
            for msg in reversed(inner_conversation_history):
                if msg['role'] == 'assistant':
                    last_response = msg['content']
                    break
            
            if not last_response:
                return False, "No assistant response found"
            
            # Only proceed if we have an LLM model for evaluation
            if not self.llm_model:
                # Skip evaluation if no model provided
                return True, "No evaluation model provided - accepting response"
            
            # Create evaluation conversation
            judge_chat = [
                {"role": "system", "content": self.checker_system_prompt},
                {"role": "user", "content": f"{self.checker_user_prompt}\n\nResponse to evaluate: {last_response}"}
            ]
            
            # Call evaluation LLM
            judge_response = self.llm_model(None, judge_chat, self.llm_parameters)
            
            # Check if evaluation criteria are met
            if self.checker_fulfill_condition(judge_response, last_response):
                return True, "Response approved by evaluator"
            else:
                self.current_trial += 1
                if self.current_trial >= self.checker_max_trial:
                    return False, f"Response rejected after {self.checker_max_trial} trials. Final feedback: {judge_response}"
                return False, f"Response needs improvement. Feedback: {judge_response}"
                
        except Exception as e:
            return False, f"Error in response evaluation: {str(e)}"
    
    def perform_action(self,
                      internal_conversation_history: List[Dict[str, str]],
                      external_conversation_history: List[Dict[str, str]],
                      response_text: str,                      
                      tools: Optional[List[Dict[str, Any]]] = None,
                      tool_functions: Optional[Dict[str, Any]] = None,
                      ) -> Tuple[bool, Dict[str, Any]]:
        """
        Perform response quality validation.
        
        Returns the response wrapped in a result dictionary if validation passes,
        or an error dictionary if validation fails.
        """
        try:
            # Create result object with the response
            result = {"response": response_text}
            
            # Validate response quality
            ok, msg = self.check_ending_condition(
                internal_conversation_history, 
                external_conversation_history,
                result,
                tools=tools,
                tool_functions=tool_functions
            )
            
            if ok:
                # Validation successful
                if self.append_on_success:
                    # if OK, then append the generated response and judge response to the external_conversation
                    external_conversation_history.extend(
                        [
                            {"role": "assistant", "content": response_text},
                            {"role": "user", "content": msg}
                        ]
                    )
                print("------------------------------------------------------")
                print(f"True")
                print(f"Generated response: {response_text}")
                print(f"Validation failed: {msg}")
                print("------------------------------------------------------")
                # return True, result
                return True, msg
            else:
                print("------------------------------------------------------")
                print(f"Generated response: {response_text}")
                print(f"Validation failed: {msg}")
                print("------------------------------------------------------")
                # Validation failed - add feedback for retry
                # if failed, then append the judge result to the internal_conversation,
                # and ask for the internal judgement loop
                internal_conversation_history.append(
                    {"role": "user", "content": msg}
                )
                return False, {"error": msg}
                
        except Exception as e:
            print(f"Error in perform_action: {str(e)}")
            return False, {"error": f"Error in perform_action: {str(e)}"}


# ---------------------------------------------
# JSON Format Checker
# ---------------------------------------------

class JSONFormatChecker(JSONResponseConditioner):
    """
    Specialized conditioner for JSON format validation with schema checking.
    
    Extends JSONResponseConditioner with:
    - Required key validation
    - Response format/schema specification
    - Detailed error messages for missing fields
    """
    
    def __init__(self,
                 response_format: Optional[Dict[str, Any]] = None,
                 required_keys: Optional[set] = None,
                 append_on_success: bool = True):
        """
        Initialize JSON format checker.
        
        Args:
            response_format: Expected JSON format/schema for error messages
            required_keys: Set of required keys that must be present
            append_on_success: Whether to append successful responses
        """
        super().__init__(append_on_success=append_on_success)
        self.response_format = response_format
        self.required_keys = required_keys or set()
    
    def check_ending_condition(self,
                              inner_conversation_history: List[Dict[str, str]],
                              outside_conversation_history: List[Dict[str, str]],
                              parsed_json: Dict[str, Any],
                              tools: Optional[List[Dict[str, Any]]] = None,
                              tool_functions: Optional[Dict[str, Any]] = None,
                              ) -> Tuple[bool, str]:
        """
        Validate JSON format and required keys.
        
        Checks that all required keys are present and provides helpful
        error messages including the expected format.
        """
        try:
            if self.required_keys:
                missing = [k for k in self.required_keys if k not in parsed_json]
                if missing:
                    error_msg = f"Missing required keys: {missing}"
                    if self.response_format:
                        error_msg += f". Expected format: {self.response_format}"
                    return False, error_msg
            return True, ""
        except Exception as e:
            return False, f"Error checking JSON format: {str(e)}"


# ---------------------------------------------
# Composite Conditioner
# ---------------------------------------------

class CompositeConditioner(Conditioner):
    """
    Runs multiple conditioners in sequence. All must pass for success.
    
    Features:
    - Sequential execution of multiple validation steps
    - Stops on first failure for fast feedback
    - Aggregates results from all conditioners
    - Manages conversation updates to avoid duplicates
    """
    
    def __init__(self, conditioners: List[Conditioner], append_on_success: bool = True):
        """
        Initialize composite conditioner.
        
        Args:
            conditioners: List of conditioners to run in sequence
            append_on_success: Whether to append successful response to conversation
        """
        super().__init__(append_on_success=append_on_success)
        self.conditioners = conditioners
    
    def check_ending_condition(self,
                              inner_conversation_history: List[Dict[str, str]],
                              outside_conversation_history: List[Dict[str, str]],
                              parsed_json: Dict[str, Any],
                              tools: Optional[List[Dict[str, Any]]] = None,
                              tool_functions: Optional[Dict[str, Any]] = None,
                              ) -> Tuple[bool, str]:
        """
        Run all conditioners' validation checks in sequence.
        
        Returns success only if ALL conditioners pass. Stops and returns
        error message from the first conditioner that fails.
        """
        for i, conditioner in enumerate(self.conditioners):
            ok, msg = conditioner.check_ending_condition(
                inner_conversation_history,
                outside_conversation_history, 
                parsed_json
            )
            if not ok:
                return False, f"Conditioner {i+1} failed: {msg}"
        return True, "All validation checks passed"
    
    def perform_action(self,
                      internal_conversation_history: List[Dict[str, str]],
                      external_conversation_history: List[Dict[str, str]],
                      response_text: str,
                      tools: Optional[List[Dict[str, Any]]] = None,
                      tool_functions: Optional[Dict[str, Any]] = None,
                      ) -> Tuple[bool, Dict[str, Any]]:
        """
        Run all conditioners' perform_action methods in sequence.
        
        Each conditioner processes the response, and the final result
        is returned. Conversation updates are managed to avoid duplicates.
        """
        # last_result = None
        full_last_result = None
        
        for i, conditioner in enumerate(self.conditioners):
            # Temporarily disable individual conditioner's append behavior
            # to prevent duplicates - we'll handle it at the composite level
            original_append = getattr(conditioner, 'append_on_success', False)
            if hasattr(conditioner, 'append_on_success'):
                conditioner.append_on_success = False
            
            try:
                ok, result = conditioner.perform_action(
                    internal_conversation_history,
                    external_conversation_history,
                    response_text,
                    tools=tools,
                    tool_functions=tool_functions
                )
                
                if not ok:
                    return False, {"error": f"Conditioner {i+1} failed: {result.get('error', 'Unknown error')}"}
                
                last_result = result
                if full_last_result is None:
                    full_last_result = []
                full_last_result.append({"conditioner": conditioner.get_name(), "result": result})
                #     full_last_result = result
                # else:
                #     full_last_result["conversation_history"] = full_last_result["conversation_history"] + internal_conversation_history
                
            finally:
                # Restore original append behavior
                if hasattr(conditioner, 'append_on_success'):
                    conditioner.append_on_success = original_append
        
        # Only append once at the composite level if all conditioners passed
        if self.append_on_success and last_result:
            # Check for and remove any duplicate additions from individual conditioners
            if (external_conversation_history and 
                len(external_conversation_history) > 0 and
                external_conversation_history[-1].get('content') == response_text):
                external_conversation_history.pop()
            
            external_conversation_history.append(
                {"role": "assistant", "content": response_text}
            )
        
        # Return full results if we've been collecting them, otherwise just the last result
        if full_last_result is not None:
            return True, {"all_results": full_last_result, "final_result": last_result}
        return True, last_result


# ---------------------------------------------
# Utility Functions
# ---------------------------------------------

def default_condition_func(judge_response: str, original_response: str) -> bool:
    """
    Default condition function for response quality evaluation.
    
    Looks for positive keywords in the judge's evaluation response.
    
    Args:
        judge_response: Response from evaluation LLM
        original_response: Original response being evaluated
        
    Returns:
        bool: True if evaluation contains positive indicators
    """
    positive_words = ['good', 'correct', 'valid', 'acceptable', 'yes', 'approved', 'satisfactory']
    return any(word in judge_response.lower() for word in positive_words)


# ---------------------------------------------
# Example Usage and Testing
# ---------------------------------------------

if __name__ == "__main__":
    """
    Example usage of the conditioner system.
    """
    
    # Example 1: Basic JSON validation
    print("=== JSON Conditioner Example ===")
    json_conditioner = JSONResponseConditioner()
    
    # Mock conversation and response
    inner_conv = [{"role": "assistant", "content": '{"status": "success", "data": [1,2,3]}'}]
    outer_conv = []
    response_text = '{"status": "success", "data": [1,2,3]}'
    
    try:
        ok, result = json_conditioner.perform_action(inner_conv, outer_conv, response_text)
        print(f"JSON validation: {ok}")
        print(f"Result: {result}")
    except Exception as e:
        print(f"JSON validation failed: {e}")
    
    # Example 2: Required keys validation
    print("\n=== Keyset Conditioner Example ===")
    keyset_conditioner = KeysetConditioner(required_keys={'status', 'data'})
    
    try:
        ok, result = keyset_conditioner.perform_action([], [], response_text)
        print(f"Keyset validation: {ok}")
        print(f"Result: {result}")
    except Exception as e:
        print(f"Keyset validation failed: {e}")
    
    # Example 3: Composite validation
    print("\n=== Composite Conditioner Example ===")
    composite = CompositeConditioner([
        JSONFormatChecker(required_keys={'status'}),
        KeysetConditioner(required_keys={'status', 'data'})
    ])
    
    try:
        ok, result = composite.perform_action([], [], response_text)
        print(f"Composite validation: {ok}")
        print(f"Result: {result}")
    except Exception as e:
        print(f"Composite validation failed: {e}")
    
    print("\n=== All examples completed ===")