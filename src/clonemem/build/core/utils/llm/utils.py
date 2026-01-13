from typing import Dict, Any
from json_repair import repair_json
import json
import logging
import re


logger = logging.getLogger(__name__)


def extract_json_from_response(response: str) -> str:
    text = response.strip()
    code_block_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if code_block_match:
        text = code_block_match.group(1).strip()
    json_start = -1
    for i, char in enumerate(text):
        if char in '{[':
            json_start = i
            break

    if json_start == -1:
        raise ValueError("No JSON object/array found in response")
    start_char = text[json_start]
    end_char = '}' if start_char == '{' else ']'

    depth = 0
    in_string = False
    escape_next = False
    json_end = -1

    for i in range(json_start, len(text)):
        char = text[i]
        if escape_next:
            escape_next = False
            continue
        if char == '\\' and in_string:
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == start_char:
            depth += 1
        elif char == end_char:
            depth -= 1
            if depth == 0:
                json_end = i + 1
                break

    if json_end == -1:
        raise ValueError("Unbalanced brackets in JSON")
    return text[json_start:json_end]


def parse_llm_response(response: str) -> Dict[str, Any] | list:
    try:
        json_str = extract_json_from_response(response)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            repaired = repair_json(json_str)
            return json.loads(repaired)
    except Exception as e:
        logger.error(f"Failed to parse integration response: {e}")
        logger.error(f"Response was: {response}")
        raise ValueError(f"Invalid JSON response from LLM: {e}")
