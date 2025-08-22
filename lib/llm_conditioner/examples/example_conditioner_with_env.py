#!/usr/bin/env python3
"""
Example usage of LLM Conditioner system with environment variable loading.

This example demonstrates:
1. Loading API keys from .env file
2. Using different conditioners for response validation
3. Combining conditioners for complex validation
4. Tool calling with conditioners
5. Custom validation logic
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing import Dict, Any, List
import env_utils
import llm_utils
from llm_conditioner.llm_conditioner_utils import (
    JSONResponseConditioner,
    KeysetConditioner,
    LLMJudgeConditioner,
    CompositeConditioner,
    JSONFormatChecker
)


def setup_environment():
    """Load environment variables from .env file."""
    try:
        # Try to load from project root first, then home directory
        env_vars = env_utils.load_env_file("../../../env")
        env_utils.set_env_vars(env_vars)
        print("✅ Environment variables loaded successfully")
        
        # Check which APIs are available
        available_apis = []
        if os.environ.get('OPENAI_API_KEY'):
            available_apis.append("OpenAI")
        if os.environ.get('ANTHROPIC_API_KEY'):
            available_apis.append("Claude")
        if os.environ.get('GEMINI_API_KEY'):
            available_apis.append("Gemini")
            
        print(f"📋 Available APIs: {', '.join(available_apis) if available_apis else 'None'}")
        return available_apis
        
    except FileNotFoundError:
        print("❌ No .env file found. Please create one with your API keys.")
        print("   Expected locations: ./env or ~/.env")
        return []


def example_1_basic_json_validation():
    """Example 1: Basic JSON response validation."""
    print("\n" + "="*60)
    print("Example 1: Basic JSON Response Validation")
    print("="*60)
    
    conversation = [
        {"role": "user", "content": "List 3 benefits of exercise in JSON format with 'benefits' key"}
    ]
    
    system_prompt = "You are a helpful assistant. Always respond in valid JSON format."
    
    try:
        result = llm_utils.try_llm_with_conditioner(
            conversation=conversation,
            system_prompt=system_prompt,
            conditioner=JSONResponseConditioner(),
            call_model=llm_utils.default_call_model,
            max_attempts=3,
            show_response=True
        )
        
        print("\n✅ Validated JSON Response:")
        print(f"Benefits: {result.get('benefits', 'Not found')}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def example_2_required_keys_validation():
    """Example 2: Validate response has required keys."""
    print("\n" + "="*60)
    print("Example 2: Required Keys Validation")
    print("="*60)
    
    conversation = [
        {"role": "user", "content": "Analyze the sentiment of 'I love sunny days!' Return JSON with 'sentiment', 'confidence', and 'explanation' keys."}
    ]
    
    system_prompt = "You are a sentiment analysis assistant. Return structured JSON responses."
    
    required_keys = {"sentiment", "confidence", "explanation"}
    
    try:
        result = llm_utils.try_llm_with_conditioner(
            conversation=conversation,
            system_prompt=system_prompt,
            conditioner=KeysetConditioner(required_keys=required_keys),
            call_model=llm_utils.default_call_model,
            max_attempts=3,
            show_response=False
        )
        
        print("\n✅ Validated Response with Required Keys:")
        print(f"Sentiment: {result.get('sentiment')}")
        print(f"Confidence: {result.get('confidence')}")
        print(f"Explanation: {result.get('explanation')}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def example_3_composite_validation():
    """Example 3: Combine multiple conditioners for complex validation."""
    print("\n" + "="*60)
    print("Example 3: Composite Validation (Multiple Conditioners)")
    print("="*60)
    
    conversation = [
        {"role": "user", "content": "Create a simple math quiz question. Return JSON with 'question', 'answer', 'difficulty', and 'topic' fields."}
    ]
    
    system_prompt = "You are a math teacher creating quiz questions. Always return structured JSON."
    
    # Combine multiple validation checks
    composite_conditioner = CompositeConditioner([
        JSONResponseConditioner(),  # First, ensure it's valid JSON
        KeysetConditioner(required_keys={"question", "answer", "difficulty", "topic"})  # Then check keys
    ])
    
    try:
        result = llm_utils.try_llm_with_conditioner(
            conversation=conversation,
            system_prompt=system_prompt,
            conditioner=composite_conditioner,
            call_model=llm_utils.default_call_model,
            max_attempts=3
        )
        
        print("\n✅ Quiz Question Generated:")
        print(f"Question: {result.get('question')}")
        print(f"Answer: {result.get('answer')}")
        print(f"Difficulty: {result.get('difficulty')}")
        print(f"Topic: {result.get('topic')}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def example_4_claude_with_tools():
    """Example 4: Using Claude with tool calling and validation."""
    print("\n" + "="*60)
    print("Example 4: Claude with Tool Calling and Validation")
    print("="*60)
    
    if not os.environ.get('ANTHROPIC_API_KEY'):
        print("⚠️ Skipping: ANTHROPIC_API_KEY not found")
        return
    
    # Define a simple calculator tool
    def calculate(operation: str, a: float, b: float) -> float:
        """Perform basic arithmetic operations."""
        operations = {
            "add": lambda x, y: x + y,
            "subtract": lambda x, y: x - y,
            "multiply": lambda x, y: x * y,
            "divide": lambda x, y: x / y if y != 0 else "Error: Division by zero"
        }
        return operations.get(operation, lambda x, y: "Unknown operation")(a, b)
    
    # Tool definition for Claude
    tools = [{
        "name": "calculate",
        "description": "Perform arithmetic calculations",
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The arithmetic operation to perform"
                },
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"}
            },
            "required": ["operation", "a", "b"]
        }
    }]
    
    tool_functions = {"calculate": calculate}
    
    conversation = [
        {"role": "user", "content": "Calculate 15 * 7 and then add 23 to the result. Show your work."}
    ]
    
    system_prompt = "You are a helpful math assistant with access to a calculator tool."
    
    try:
        # Note: Tool support requires using call_claude_model directly
        from llm_claude_utils import call_claude_model
        
        result = call_claude_model(
            conversation=conversation,
            system_prompt=system_prompt,
            tools=tools,
            tool_functions=tool_functions,
            return_full_response=True
        )
        
        print("\n✅ Claude Response with Tools:")
        print(f"Final Answer: {result['text']}")
        
        if result['tool_results']:
            print("\n🔧 Tool Calls Made:")
            for tool_result in result['tool_results']:
                print(f"  - {tool_result['tool_name']}({tool_result['parameters']})")
                print(f"    Result: {tool_result.get('result', tool_result.get('error'))}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def example_5_custom_validation_logic():
    """Example 5: Custom validation logic with LLM Judge."""
    print("\n" + "="*60)
    print("Example 5: Custom Validation with LLM Judge")
    print("="*60)
    
    # Custom validation function
    def check_professional_tone(judge_response: str, original_response: str) -> bool:
        """Check if the response is deemed professional by the judge."""
        return "professional" in judge_response.lower() and "appropriate" in judge_response.lower()
    
    conversation = [
        {"role": "user", "content": "Write a brief email declining a meeting invitation."}
    ]
    
    system_prompt = "You are a professional email writer."
    
    # Use LLM as a judge to validate response quality
    judge_conditioner = LLMJudgeConditioner(
        checker_system_prompt="You are evaluating email professionalism. Say 'professional and appropriate' if the email is well-written, polite, and professional.",
        checker_user_prompt="Is this email professional and appropriate for business communication?",
        checker_fulfill_condition=check_professional_tone,
        llm_model=llm_utils.default_call_model,
        checker_max_trial=2
    )
    
    try:
        result = llm_utils.try_llm_with_conditioner(
            conversation=conversation,
            system_prompt=system_prompt,
            conditioner=judge_conditioner,
            call_model=llm_utils.default_call_model,
            max_attempts=3,
            show_response=True
        )
        
        print("\n✅ Professional Email Generated and Validated")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def example_6_gemini_with_validation():
    """Example 6: Using Gemini with response validation."""
    print("\n" + "="*60)
    print("Example 6: Gemini with Response Validation")
    print("="*60)
    
    if not os.environ.get('GEMINI_API_KEY'):
        print("⚠️ Skipping: GEMINI_API_KEY not found")
        return
    
    conversation = [
        {"role": "user", "content": "Generate a recipe in JSON format with 'name', 'ingredients' (as array), 'prep_time', and 'instructions' (as array)."}
    ]
    
    system_prompt = "You are a helpful cooking assistant. Provide recipes in structured JSON format."
    
    # Define expected format for better error messages
    expected_format = {
        "name": "string",
        "ingredients": ["ingredient1", "ingredient2"],
        "prep_time": "string",
        "instructions": ["step1", "step2"]
    }
    
    format_checker = JSONFormatChecker(
        response_format=expected_format,
        required_keys={"name", "ingredients", "prep_time", "instructions"}
    )
    
    try:
        result = llm_utils.try_llm_with_conditioner(
            conversation=conversation,
            system_prompt=system_prompt,
            conditioner=format_checker,
            call_model=llm_utils.call_gemini_2_5_flash_model,
            max_attempts=3
        )
        
        print("\n✅ Recipe Generated:")
        print(f"Recipe: {result.get('name')}")
        print(f"Prep Time: {result.get('prep_time')}")
        print(f"Ingredients: {', '.join(result.get('ingredients', []))}")
        print("Instructions:")
        for i, step in enumerate(result.get('instructions', []), 1):
            print(f"  {i}. {step}")
        
    except Exception as e:
        print(f"❌ Error: {e}")


def main():
    """Run all examples."""
    print("\n" + "🚀 LLM Conditioner Examples with Environment Loading " + "🚀")
    
    # Setup environment
    available_apis = setup_environment()
    
    if not available_apis:
        print("\n⚠️ No API keys found. Please configure your .env file.")
        print("\nExample .env file content:")
        print("OPENAI_API_KEY=your-openai-key-here")
        print("ANTHROPIC_API_KEY=your-anthropic-key-here")
        print("GEMINI_API_KEY=your-gemini-key-here")
        return
    
    # Run examples based on available APIs
    if "OpenAI" in available_apis:
        example_1_basic_json_validation()
        example_2_required_keys_validation()
        example_3_composite_validation()
        example_5_custom_validation_logic()
    
    if "Claude" in available_apis:
        example_4_claude_with_tools()
    
    if "Gemini" in available_apis:
        example_6_gemini_with_validation()
    
    print("\n" + "="*60)
    print("✅ All examples completed!")
    print("="*60)


if __name__ == "__main__":
    main()