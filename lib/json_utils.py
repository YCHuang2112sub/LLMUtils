import re
import subprocess
import tempfile
import os
import codecs
import string
import unicodedata
import ast
import re
from typing import Any    
# import time
# import json
# from typing import Optional, Dict


def extract_json_block(text: str) -> str:
    """
    Extract the JSON block enclosed within ```json ... ``` from the input text.
    Returns the raw JSON string (object or array).
    """
    match = re.search(r"```json\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""

def extract_json_string_from_text(text: str) -> str:
    """Extract JSON array or object from a string, even if surrounded by text or markdown."""
    match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', text)
    if match:
        return match.group(0)
    return ""

def extract_key_value_ast(text: str, key: str) -> Any:
    """
    Find the given key in the text and parse its value using ast.literal_eval.
    Works even if the text is not valid full JSON, just contains Python-dict-like syntax.
    """
    # Match "'KEY': <value>" or '"KEY": <value>'
    pattern = re.compile(
        rf"['\"]{re.escape(key)}['\"]\s*:\s*(.+?)(?=, ['\"]\w+['\"]\s*:|}}|\n|$)",
        re.DOTALL
    )
    match = pattern.search(text)
    if not match:
        return None

    value_str = match.group(1).strip()
    try:
        # Safely evaluate the value as Python literal
        return ast.literal_eval(value_str)
    except Exception:
        return value_str


# def extract_json_from_markdown_code_block(response: str) -> str:
#     """
#     Sanitize a model-generated response by:
#     - Stripping leading/trailing whitespace
#     - Removing markdown-style code blocks (e.g., ```json ... ```)
#     """

#     # Check and remove markdown-style code block
#     if response.startswith('```'):
#         lines = response.split('\n')
#         json_lines = []
#         in_code_block = False
#         for line in lines:
#             if line.strip().startswith('```'):
#                 if in_code_block:
#                     break  # End of code block
#                 else:
#                     in_code_block = True
#                     continue
#             if in_code_block:
#                 json_lines.append(line)
#         response = '\n'.join(json_lines)

#         # Remove any explanatory text before/after JSON
#         json_start = response.find('{')
#         json_end = response.rfind('}') + 1
#         if json_start != -1 and json_end != 0:
#             response = response[json_start:json_end]
#     return response

def escape_newlines_in_strings(json_text: str) -> str:
    string_pattern = re.compile(r'"((?:[^"\\]|\\.)*)"')

    def escape_content(m):
        content = m.group(1)
        escaped = content.replace('\n', '\\n').replace('\r', '\\r')
        return f'"{escaped}"'

    return string_pattern.sub(escape_content, json_text)


def remove_trailing_commas_recursive(json_text: str) -> str:
    object_pattern = re.compile(r'\{[^{}]*\}')
    array_pattern = re.compile(r'\[[^\[\]]*\]')

    def remove_commas(segment: str) -> str:
        return re.sub(r',\s*(?=[}\]])', '', segment)

    new_text = object_pattern.sub(lambda m: remove_commas(m.group(0)), json_text)
    new_text = array_pattern.sub(lambda m: remove_commas(m.group(0)), new_text)

    if new_text != json_text:
        return remove_trailing_commas_recursive(new_text)
    return new_text


def fix_missing_commas_recursive(json_text: str) -> str:
    pattern = re.compile(
        r'(".*?"\s*:\s*(?:".*?"|\d+(?:\.\d+)?|true|false|null))(\s*)(".*?"\s*:)'
    )

    def insert_comma(m):
        return f"{m.group(1)},{m.group(2)}{m.group(3)}"

    new_text = pattern.sub(insert_comma, json_text)

    if new_text != json_text:
        return fix_missing_commas_recursive(new_text)
    return new_text

def escape_multiline_strings(text: str) -> str:
    # Matches the "MCV": "...." field with multi-line content
    pattern = re.compile(r'"MCV"\s*:\s*"((?:.|\n)*?)"', re.DOTALL)

    def replacer(match):
        raw_content = match.group(1)
        escaped = (
            raw_content
            .replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace('\n', '\\n')
        )
        return f'"MCV": "{escaped}"'

    return pattern.sub(replacer, text)


def fix_json_with_jsonlint(broken_json_str: str) -> str:
    # print(f"broken_json_str: {broken_json_str}")
    # print(f"current working directory: {os.getcwd()}")
    
    # Create temp file in D:/Temp directory
    temp_dir = "D:/Temp"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir, exist_ok=True)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode='w', encoding='utf-8', dir=temp_dir) as temp_input:
        temp_input.write(broken_json_str)
        temp_input_path = temp_input.name
    # print("temp_input_path: ", temp_input_path)
    # print(f"✅ File created: {temp_input_path}")
    # print(f"✅ File exists: {os.path.exists(temp_input_path)}")
    # print(f"✅ File size: {os.path.getsize(temp_input_path)} bytes")

    # # wait for the temp file to be created
    # while not os.path.exists(temp_input_path):
    #     time.sleep(0.1)
    
    # File is now closed, safe to access
    try:
        # print(f"🔍 About to run jsonlint on: {temp_input_path}")
        # print(f"🔍 File still exists: {os.path.exists(temp_input_path)}")
        
        # Try to find jsonlint
        jsonlint_cmd = "C:\\Users\\User\\AppData\\Roaming\\npm\\jsonlint.cmd"
        if not os.path.exists(jsonlint_cmd):
            jsonlint_cmd = "jsonlint"  # fallback to PATH
        
        # print(f"🔍 Using jsonlint: {jsonlint_cmd}")
        
        result = subprocess.run(
            [jsonlint_cmd, temp_input_path],
            capture_output=True,
            text=True,
            encoding='utf-8',
        )
                
        # print(f"jsonlint stdout: {result.stdout}")
        # print(f"jsonlint stderr: {result.stderr}")
        # print(f"jsonlint return code: {result.returncode}")
        
        if result.returncode != 0:
            raise RuntimeError(f"jsonlint error:\n{result.stderr}. \n\n jsonlint output: {result.stdout}")

        return result.stdout
    finally:
        # Clean up the temp file
        try:
            os.remove(temp_input_path)
        except OSError as e:
            print(f"Warning: Could not remove temp file {temp_input_path}: {e}")

def sanitize_json_string(text: str, using_jsonlint: bool = True) -> str:
    text = text.strip()
    # text = extract_json_from_markdown_code_block(text)
    text01 = extract_json_block(text)
    if text01 == "":
        text = extract_json_string_from_text(text)
    else:
        text = text01
    text = escape_newlines_in_strings(text)
    text = fix_missing_commas_recursive(text)
    text = remove_trailing_commas_recursive(text)
    text = escape_multiline_strings(text)
    if using_jsonlint:
        try:
            text = fix_json_with_jsonlint(text)
        except Exception as e:
            # print(f"❌ Error in jsonlint: {e}")
            raise Exception(f"{e}")
    # print(text)
    # print(type(text))
    return text


def decode_escape_sequences(data):
    """
    Recursively decode escape sequences (\n, \t, \\, etc.) in strings within nested data structures.
    Only processes actual strings, leaves other types unchanged.
    """
    if isinstance(data, str):
        try:
            return codecs.decode(data, 'unicode_escape')
        except (UnicodeDecodeError, TypeError):
            return data  # fallback if conversion fails
    
    elif isinstance(data, dict):
        # Recursively process dictionary values
        return {key: decode_escape_sequences(value) for key, value in data.items()}
    
    elif isinstance(data, list):
        # Recursively process list items
        return [decode_escape_sequences(item) for item in data]
    
    elif isinstance(data, tuple):
        # Recursively process tuple items
        return tuple(decode_escape_sequences(item) for item in data)
    
    else:
        # Return other types unchanged (int, float, bool, None, etc.)
        return data

def replace_non_printable(text: str) -> str:
    """
    Replace every non-printable character in `text` with a whitespace.
    """
    printable_chars = set(string.printable)
    return ''.join(ch if ch in printable_chars else ' ' for ch in text)

if __name__ == "__main__":
    print(sanitize_json_string("""
{
    "Title": "The state should require comprehensive genetic testing for all citizens to identify and potentially mitigate devastating genetic conditions before they manifest.",
    "MCV": "In our advanced medical era, we have the technological capability to prevent immense human suffering through mandatory genetic screening for severe hereditary diseases. I argue that the state should require comprehensive genetic testing for all citizens to identify and potentially mitigate devastating genetic conditions before they manifest.",
    "Thoughts": "I think the state should require comprehensive genetic testing for all citizens to identify and potentially mitigate devastating genetic conditions before they manifest."
}
"""))



