"""Berkeley Function Calling Leaderboard (BFCL v3): non-live `simple` (400) and `multiple` (200) Python categories.

Upstream of record: `ShishirPatil/gorilla` @ cd9429ccf3d4d04156affe883c495b3b047e6b64 (Apache-2.0), the last BFCL v3
state of `berkeley-function-call-leaderboard/bfcl_eval`, whose `data/` files are byte-identical to the pinned
Hugging Face sources. A text response is scored the way upstream scores a prompting (non-FC) model:

1. Prompt: `func_doc_language_specific_pre_processing` + `system_prompt_pre_processing_chat_model`
   (`DEFAULT_SYSTEM_PROMPT`), folded into the user turn by `convert_system_prompt_into_user_prompt` +
   `combine_consecutive_user_prompts` (BenchRunner cases carry one prompt).
2. Decoding: `default_decode_ast_prompting` -> `ast_parse` -> `resolve_ast_call` / `resolve_ast_by_type`; the
   response must be Python call syntax `[func(a=1), ...]`. A decoding failure or a result that is not
   `[{name: {param: value}}]` (`is_function_calling_format_output`) is invalid.
3. Checking: `eval_checker/ast_eval/ast_checker.py::ast_checker` for language "Python", with function names compared
   as given (prompting models have `underscore_to_dot=False`).
4. Aggregation: per-category accuracy (`summary`: `simple`, `multiple`), whose unweighted mean is the headline, as
   `eval_runner_helper` combines categories.
"""

# Transcribed upstream functions keep upstream's statement shapes.
# ruff: noqa: RUF005, RUF015, SIM102, SIM108

from __future__ import annotations

import ast
import builtins
import copy
import dataclasses
import json
import operator
import platform
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import generate, score
from ..dataset import Case, Source
from ..grades import GradedRecord
from ..types import FunctionSolver, ProvenanceClass, ScoringError, Solver, SolveResult, UpstreamPin
from ._code_utils import strip_thinking

COMMIT = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
EVAL_REPO = "ShishirPatil/gorilla"
EVAL_COMMIT = "cd9429ccf3d4d04156affe883c495b3b047e6b64"
SOURCES = (
    Source(
        file="BFCL_v3_simple.json",
        url=f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/{COMMIT}/BFCL_v3_simple.json",
        sha256="fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158",
    ),
    Source(
        file="BFCL_v3_multiple.json",
        url=f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/{COMMIT}/BFCL_v3_multiple.json",
        sha256="aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    ),
    Source(
        file="possible_answer_simple.json",
        url=f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/{COMMIT}/possible_answer/BFCL_v3_simple.json",
        sha256="2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee",
    ),
    Source(
        file="possible_answer_multiple.json",
        url=f"https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/{COMMIT}/possible_answer/BFCL_v3_multiple.json",
        sha256="244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    ),
)
CATEGORIES = ("simple", "multiple")
# Decoding is Python's own `ast` (parse, unparse, compile), so the interpreter version is part of the grader.
GRADING_REVISION = f"{EVAL_REPO}@{EVAL_COMMIT}; python {platform.python_version()}"

# ---- Prompt: bfcl_eval/constants/default_prompts.py and model_handler/utils.py @ cd9429c (Apache-2.0) ----

DEFAULT_SYSTEM_PROMPT_WITHOUT_FUNC_DOC = """You are an expert in composing functions. You are given a question and a set of possible functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.
You should only return the function calls in your response.

If you decide to invoke any of the function(s), you MUST put it in the format of [func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)]
You SHOULD NOT include any other text in the response.

At each turn, you should try your best to complete the tasks requested by the user within the current turn. Continue to output functions to call until you have fulfilled the user's request to the best of your ability. Once you have no more functions to call, the system will consider the current turn complete and proceed to the next turn or task.
"""

DEFAULT_SYSTEM_PROMPT = (
    DEFAULT_SYSTEM_PROMPT_WITHOUT_FUNC_DOC
    + """
Here is a list of functions in JSON format that you can invoke.\n{functions}\n
"""
)


def _get_language_specific_hint(test_category: str) -> str:
    if test_category == "java":
        return " Note that the provided function is in Java 8 SDK syntax."
    elif test_category == "javascript":
        return " Note that the provided function is in JavaScript syntax."
    else:
        return " Note that the provided function is in Python 3 syntax."


def func_doc_language_specific_pre_processing(function: list, test_category: str) -> list:
    """Upstream's function, Python categories only (the Java and JavaScript rewrites do not apply here)."""
    if len(function) == 0:
        return function

    assert type(function) is list
    for item in function:
        # Add language specific hints to the function description
        item["description"] = item["description"] + _get_language_specific_hint(test_category)
    return function


def system_prompt_pre_processing_chat_model(prompts: list[dict], function_docs: list, test_category: str) -> list[dict]:
    assert type(prompts) is list

    system_prompt_template = DEFAULT_SYSTEM_PROMPT

    system_prompt = system_prompt_template.format(functions=function_docs)

    # System prompt must be in the first position
    # If the question comes with a system prompt, append its content at the end of the chat template.
    if prompts[0]["role"] == "system":
        prompts[0]["content"] = system_prompt + "\n\n" + prompts[0]["content"]
    # Otherwise, use the system prompt template to create a new system prompt.
    else:
        prompts.insert(
            0,
            {"role": "system", "content": system_prompt},
        )

    return prompts


def convert_system_prompt_into_user_prompt(prompts: list[dict]) -> list[dict]:
    for prompt in prompts:
        if prompt["role"] == "system":
            prompt["role"] = "user"
    return prompts


def combine_consecutive_user_prompts(prompts: list[dict]) -> list[dict]:
    combined_prompts = []
    for prompt in prompts:
        if prompt["role"] == "user" and combined_prompts and combined_prompts[-1]["role"] == "user":
            combined_prompts[-1]["content"] += "\n\n" + prompt["content"]
        else:
            combined_prompts.append(prompt)

    return combined_prompts


def build_prompt(question: list, functions: list, test_category: str) -> str:
    """The prompting handlers' first-turn messages (`_pre_query_processing_prompting`), as one user turn."""
    docs = func_doc_language_specific_pre_processing(copy.deepcopy(functions), test_category)
    messages = system_prompt_pre_processing_chat_model(copy.deepcopy(question[0]), docs, test_category)
    messages = combine_consecutive_user_prompts(convert_system_prompt_into_user_prompt(messages))
    if len(messages) != 1:
        raise ValueError(f"BFCL entry does not reduce to one user turn ({len(messages)} messages)")
    return str(messages[0]["content"])


# ---- Decoding: model_handler/utils.py @ cd9429c ----


def default_decode_ast_prompting(result: str, language: str = "Python") -> list[dict]:
    result = result.strip("`\n ")
    if not result.startswith("["):
        result = "[" + result
    if not result.endswith("]"):
        result = result + "]"
    decoded_output = ast_parse(result, language)
    return decoded_output


def ast_parse(input_str: str, language: str = "Python") -> list[dict]:
    if language != "Python":
        raise NotImplementedError(f"Unsupported language: {language}")
    cleaned_input = input_str.strip("[]'")
    parsed = ast.parse(cleaned_input, mode="eval")
    extracted = []
    if isinstance(parsed.body, ast.Call):
        extracted.append(resolve_ast_call(parsed.body))
    else:
        for elem in parsed.body.elts:  # type: ignore[attr-defined]
            assert isinstance(elem, ast.Call)
            extracted.append(resolve_ast_call(elem))
    return extracted


def resolve_ast_call(elem: ast.Call) -> dict:
    # Handle nested attributes for deeply nested module paths
    func_parts = []
    func_part = elem.func
    while isinstance(func_part, ast.Attribute):
        func_parts.append(func_part.attr)
        func_part = func_part.value
    if isinstance(func_part, ast.Name):
        func_parts.append(func_part.id)
    func_name = ".".join(reversed(func_parts))
    args_dict = {}
    for arg in elem.keywords:
        output = resolve_ast_by_type(arg.value)
        args_dict[arg.arg] = output
    return {func_name: args_dict}


def resolve_ast_by_type(value: ast.AST) -> Any:
    """Upstream's function. Its `eval(ast.unparse(value))` for `BinOp` (and `Lambda`) is `_eval_binop` here."""
    if isinstance(value, ast.Constant):
        if value.value is Ellipsis:
            output = "..."
        else:
            output = value.value
    elif isinstance(value, ast.UnaryOp):
        output = -value.operand.value  # type: ignore[attr-defined]
    elif isinstance(value, ast.List):
        output = [resolve_ast_by_type(v) for v in value.elts]
    elif isinstance(value, ast.Dict):
        output = {resolve_ast_by_type(k): resolve_ast_by_type(v) for k, v in zip(value.keys, value.values, strict=False)}  # type: ignore[arg-type]
    elif isinstance(value, ast.BinOp):  # Added this condition to handle function calls as arguments
        output = _eval_binop(value)
    elif isinstance(value, ast.Name):
        output = value.id
    elif isinstance(value, ast.Call):
        if len(value.keywords) == 0:
            output = ast.unparse(value)
        else:
            output = resolve_ast_call(value)
    elif isinstance(value, ast.Tuple):
        output = tuple(resolve_ast_by_type(v) for v in value.elts)
    elif isinstance(value, ast.Lambda):
        # Upstream: `eval(ast.unparse(value.body[0].value))`; a lambda's body is one expression, so indexing it raises.
        raise TypeError(f"'{type(value.body).__name__}' object is not subscriptable")
    elif isinstance(value, ast.Subscript):
        # Upstream first tries `value.body[0]`, which a Subscript lacks, then falls back to this string.
        output = ast.unparse(value.value) + "[" + ast.unparse(value.slice) + "]"
    else:
        raise Exception(f"Unsupported AST type: {type(value)}")
    return output


# Names `eval` resolves inside upstream's resolve_ast_by_type: its local `value`, model_handler/utils.py's globals, builtins.
_UTILS_GLOBALS = """Callable DEFAULT_SYSTEM_PROMPT GORILLA_TO_OPENAPI List ModelStyle Optional Type Union _cast_to_openai_type
        _convert_value _function_calls_valid_format_and_invoke_extraction _get_language_specific_hint ast ast_parse
        builtins combine_consecutive_user_prompts construct_format_parameters_prompt construct_format_tool_for_claude_prompt
        construct_tool_use_system_prompt convert_system_prompt_into_user_prompt convert_to_function_call convert_to_tool
        convert_value copy decoded_output_to_execution_list default_decode_ast_prompting default_decode_execute_prompting
        extract_last_user_message extract_system_prompt format_execution_results_prompting
        func_doc_language_specific_pre_processing json operator parse_java_function_call parse_javascript_function_call
        parse_nested_value re reduce resolve_ast_by_type resolve_ast_call retry retry_if_exception_message
        retry_if_exception_type retry_with_backoff system_prompt_pre_processing_chat_model wait_random_exponential"""
_UPSTREAM_EVAL_NAMES = frozenset(
    {"value", "__builtins__", "__name__", "__file__", "__doc__", "__package__", "__spec__", "__loader__"}
    | set(dir(builtins))
    | set(_UTILS_GLOBALS.split())
)
_LITERAL_NODES = (ast.Constant, ast.BinOp, ast.UnaryOp, ast.Tuple, ast.List, ast.Set, ast.Dict)
# Nodes that skip evaluating, or bind, names, so an unknown name inside them does not prove `eval` raises.
_DEFERRED_NODES = (ast.BoolOp, ast.IfExp, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.NamedExpr)
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
    ast.MatMult: operator.matmul,
}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_, ast.Invert: operator.invert}
_MAX_INT_BITS = 1_000_000
_MAX_SEQUENCE_LEN = 10_000_000


def _eval_binop(node: ast.BinOp) -> Any:
    """`eval(ast.unparse(node))` without executing model text on the host.

    Literal arithmetic is evaluated, raising what `eval` raises. An expression naming something `eval` cannot resolve
    raises `NameError`, as upstream's does. Anything else (a call, attribute or name `eval` would resolve, or a result
    too large to compute safely) cannot be reproduced here and is unmeasured.
    """
    # Upstream's own unparse and compile (no execution) first, so recursion and compile errors match eval's.
    compile(ast.unparse(node), "<string>", "eval")
    nodes = list(ast.walk(node))
    if all(isinstance(n, _LITERAL_NODES + (ast.operator, ast.unaryop, ast.expr_context)) for n in nodes):
        return _literal(node)
    if not any(isinstance(n, _DEFERRED_NODES) for n in nodes):
        for n in nodes:
            if isinstance(n, ast.Name) and n.id not in _UPSTREAM_EVAL_NAMES:
                raise NameError(f"name {n.id!r} is not defined")
    raise ScoringError("bfcl: a response argument needs upstream's eval() of a non-literal expression, which is not run here")


def _literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_literal(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_literal(e) for e in node.elts]
    if isinstance(node, ast.Set):
        return {_literal(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise ScoringError("bfcl: dict unpacking inside an evaluated argument is not reproduced")
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values, strict=True)}  # type: ignore[arg-type]
    if isinstance(node, ast.UnaryOp):
        return _UNARYOPS[type(node.op)](_literal(node.operand))
    if isinstance(node, ast.BinOp):
        left, right = _literal(node.left), _literal(node.right)
        _guard_size(node.op, left, right)
        return _BINOPS[type(node.op)](left, right)
    raise ScoringError(f"bfcl: unsupported node {type(node).__name__} inside an evaluated argument")


def _guard_size(op: ast.operator, left: Any, right: Any) -> None:
    """Refuse results whose computation upstream's eval would spend unbounded time or memory on."""
    too_big = False
    ints = isinstance(left, int) and isinstance(right, int)
    sequences = (str, bytes, list, tuple)
    if isinstance(op, ast.Pow) and ints and right > 0 and abs(left) > 1:
        too_big = right * abs(left).bit_length() > _MAX_INT_BITS
    elif isinstance(op, ast.LShift) and ints and left != 0:
        too_big = right + left.bit_length() > _MAX_INT_BITS
    elif isinstance(op, ast.Mult) and ints:
        too_big = left.bit_length() + right.bit_length() > _MAX_INT_BITS
    elif isinstance(op, ast.Mult):
        for seq, n in ((left, right), (right, left)):
            if isinstance(seq, sequences) and isinstance(n, int):
                too_big = too_big or len(seq) * max(n, 0) > _MAX_SEQUENCE_LEN
    elif isinstance(op, ast.Add) and isinstance(left, sequences) and isinstance(right, sequences):
        too_big = len(left) + len(right) > _MAX_SEQUENCE_LEN
    elif isinstance(op, ast.Mod) and isinstance(left, str | bytes):
        too_big = True  # printf-style widths can request unbounded padding
    if too_big:
        raise ScoringError("bfcl: an evaluated argument is too large to compute safely")


def is_function_calling_format_output(decoded_output: Any) -> bool:
    """bfcl_eval/utils.py @ cd9429c."""
    if type(decoded_output) is not list:
        return False
    for item in decoded_output:
        if type(item) is not dict:
            return False
        # Check for `{func1: {param1: val1, param2: val2, ...}}`, should only have one key-value pair
        if len(item) != 1:
            return False
        # Check for `{param1: val1, param2: val2, ...}`; the parameter-value pairs should be a dictionary
        if type(list(item.values())[0]) is not dict:
            return False
    return True


# ---- Checking: eval_checker/ast_eval/ast_checker.py @ cd9429c, language "Python" ----

PYTHON_TYPE_MAPPING = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}

# This is the list of types that we need to recursively check its values
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]


def ast_checker(func_description, model_output, possible_answer, language, test_category, model_name=None):
    if "parallel" in test_category:
        raise NotImplementedError("parallel categories are not part of this benchmark")

    elif "multiple" in test_category:
        return multiple_function_checker(func_description, model_output, possible_answer, language, model_name)

    else:
        if len(model_output) != 1:
            return {
                "valid": False,
                "error": ["Wrong number of functions."],
                "error_type": "simple_function_checker:wrong_count",
            }

        return simple_function_checker(func_description[0], model_output[0], possible_answer[0], language, model_name)


def find_description(func_descriptions, name):
    if type(func_descriptions) is list:
        for func_description in func_descriptions:
            if func_description["name"] == name:
                return func_description
        return None
    else:
        # it is a dict, there is only one function
        return func_descriptions


def get_possible_answer_type(possible_answer: list):
    for answer in possible_answer:
        if answer != "":  # Optional parameter
            return type(answer)
    return None


def convert_func_name(function_name, model_name):
    """Upstream rewrites "." to "_" only for models with `underscore_to_dot`; prompting models have it False."""
    return function_name


def type_checker(
    param: str,
    value,
    possible_answer: list,
    expected_type_description: str,
    expected_type_converted,
    nested_type_converted,
):
    # NOTE: This type checker only supports nested type checking for one level deep.

    result = {
        "valid": True,
        "error": [],
        "is_variable": False,
        "error_type": "type_error:simple",
    }

    is_variable = False
    # check for the case where a variable is used instead of a actual value.
    # use the type in possible_answer as the expected type
    possible_answer_type = get_possible_answer_type(possible_answer)
    # if possible_answer only contains optional parameters, we can't determine the type
    if possible_answer_type is not None:
        if possible_answer_type != expected_type_converted:
            is_variable = True

    # value is the same type as in function description
    if type(value) is expected_type_converted:
        # We don't need to do recursive check for simple types
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        else:
            for possible_answer_item in possible_answer:
                flag = True  # Each parameter should match to at least one possible answer type.
                # Here, we assume that each item should be the same type. We could also relax it.
                if type(possible_answer_item) is list:
                    for value_item in value:
                        checker_result = type_checker(
                            param,
                            value_item,
                            possible_answer_item,
                            str(nested_type_converted),
                            nested_type_converted,
                            None,
                        )
                        if not checker_result["valid"]:
                            flag = False
                            break

                if flag:
                    return {"valid": True, "error": [], "is_variable": is_variable}

            result["valid"] = False
            result["error"] = [
                f"Nested type checking failed for parameter {param!r}. Expected outer type {expected_type_description} with inner type {nested_type_converted!s}. Parameter value: {value!r}."
            ]
            result["error_type"] = "type_error:nested"

    # value is not as expected, check for the case where a variable is used instead of a actual value
    # use the type in possible_answer as the expected type
    possible_answer_type = get_possible_answer_type(possible_answer)
    # if possible_answer only contains optional parameters, we can't determine the type
    if possible_answer_type is not None:
        if type(value) is possible_answer_type:
            result["is_variable"] = True
            return result

    result["valid"] = False
    result["error"].append(
        f"Incorrect type for parameter {param!r}. Expected type {expected_type_description}, got {type(value).__name__}. Parameter value: {value!r}."
    )
    result["error_type"] = "type_error:simple"
    return result


def standardize_string(input_string: str):
    # This function standardizes the string by removing all the spaces, ",./-_*^" punctuation, and converting it to lowercase
    # It will also convert all the single quotes to double quotes
    regex_string = r"[ \,\.\/\-\_\*\^]"
    return re.sub(regex_string, "", input_string).lower().replace("'", '"')


def string_checker(param: str, model_output: str, possible_answer: list):
    standardize_possible_answer = []
    standardize_model_output = standardize_string(model_output)
    for i in range(len(possible_answer)):
        if type(possible_answer[i]) is str:
            standardize_possible_answer.append(standardize_string(possible_answer[i]))

    if standardize_model_output not in standardize_possible_answer:
        return {
            "valid": False,
            "error": [f"Invalid value for parameter {param!r}: {model_output!r}. Expected one of {possible_answer}. Case insensitive."],
            "error_type": "value_error:string",
        }

    return {"valid": True, "error": []}


def list_checker(param: str, model_output: list, possible_answer: list):
    # Convert the tuple to a list

    standardize_model_output = list(model_output)

    # If the element in the list is a string, we need to standardize it
    for i in range(len(standardize_model_output)):
        if type(standardize_model_output[i]) is str:
            standardize_model_output[i] = standardize_string(model_output[i])

    standardize_possible_answer = []
    # We also need to standardize the possible answers
    for i in range(len(possible_answer)):
        standardize_possible_answer.append([])
        for j in range(len(possible_answer[i])):
            if type(possible_answer[i][j]) is str:
                standardize_possible_answer[i].append(standardize_string(possible_answer[i][j]))
            else:
                standardize_possible_answer[i].append(possible_answer[i][j])

    if standardize_model_output not in standardize_possible_answer:
        return {
            "valid": False,
            "error": [f"Invalid value for parameter {param!r}: {model_output!r}. Expected one of {possible_answer}."],
            "error_type": "value_error:list/tuple",
        }

    return {"valid": True, "error": []}


def dict_checker(param: str, model_output: dict, possible_answers: list):
    # This function works for simple dictionaries, but not dictionaries with nested dictionaries.
    # The current dataset only contains simple dictionaries, so this is sufficient.

    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for i in range(len(possible_answers)):
        if possible_answers[i] == "":
            continue

        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}

        flag = True

        possible_answer = possible_answers[i]
        # possible_anwer is a single dictionary

        for key, value in model_output.items():
            if key not in possible_answer:
                result["valid"] = False
                result["error"].append(f"Unexpected dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break

            standardize_value = value
            # If the value is a string, we need to standardize it
            if type(value) is str:
                standardize_value = standardize_string(value)

            # We also need to standardize the possible answers if they are string
            standardize_possible_answer = []
            for i in range(len(possible_answer[key])):  # upstream reuses the loop variable
                if type(possible_answer[key][i]) is str:
                    standardize_possible_answer.append(standardize_string(possible_answer[key][i]))
                else:
                    standardize_possible_answer.append(possible_answer[key][i])

            if standardize_value not in standardize_possible_answer:
                result["valid"] = False
                result["error"].append(f"Invalid value for parameter {key!r}: {value!r}. Expected one of {standardize_possible_answer}.")
                result["error_type"] = "value_error:dict_value"
                flag = False
                break

        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["valid"] = False
                result["error"].append(f"Missing dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break

        if flag:
            return {"valid": True, "error": []}

    return result


def list_dict_checker(param: str, model_output: list, possible_answers: list):
    # This function takes in a list of dictionaries and checks if each dictionary is valid
    # The order of the dictionaries in the list must match the order of the possible answers

    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}

    for answer_index in range(len(possible_answers)):
        flag = True  # True means so far, all dictionaries are valid

        # Only proceed if the number of dictionaries in the list matches the number of dictionaries in the possible answers
        if len(model_output) != len(possible_answers[answer_index]):
            result["valid"] = False
            result["error"] = ["Wrong number of dictionaries in the list."]
            result["error_type"] = "value_error:list_dict_count"
            flag = False
            continue

        for dict_index in range(len(model_output)):
            result = dict_checker(
                param,
                model_output[dict_index],
                [possible_answers[answer_index][dict_index]],
            )
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}

    return result


def simple_function_checker(
    func_description: dict,
    model_output: dict,
    possible_answer: dict,
    language: str,
    model_name,
):
    possible_answer = list(possible_answer.values())[0]
    # Extract function name and parameters details
    func_name = func_description["name"]
    param_details = func_description["parameters"]["properties"]
    required_params = func_description["parameters"]["required"]

    # Initialize a result dictionary
    result = {
        "valid": True,
        "error": [],
        "error_type": "simple_function_checker:unclear",
    }

    func_name = convert_func_name(func_name, model_name)

    # Check if function name matches
    if func_name not in model_output:
        result["valid"] = False
        result["error"].append(f"Function name {func_name!r} not found in model output.")
        result["error_type"] = "simple_function_checker:wrong_func_name"
        return result

    model_params = model_output[func_name]

    # Check for required parameters in model output
    for param in required_params:
        if param not in model_params:
            result["valid"] = False
            result["error"].append(f"Missing required parameter: {param!r}.")
            result["error_type"] = "simple_function_checker:missing_required"
            return result

    # Validate types and values for each parameter in model output
    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            result["valid"] = False
            result["error"].append(f"Unexpected parameter: {param!r}.")
            result["error_type"] = "simple_function_checker:unexpected_param"
            return result

        full_param_details = param_details[param]
        expected_type_description = full_param_details["type"]  # This is a string
        is_variable = False
        nested_type_converted = None

        if language != "Python":
            raise NotImplementedError(f"language {language!r} is not part of this benchmark")
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type = param_details[param]["items"]["type"]
            nested_type_converted = PYTHON_TYPE_MAPPING[nested_type]

        # We convert all tuple value to list when the expected type is tuple.
        if expected_type_description == "tuple" and type(value) is tuple:
            value = list(value)

        # Allow python auto conversion from int to float
        if language == "Python" and expected_type_description == "float" and type(value) is int:
            value = float(value)

        # Type checking
        type_check_result = type_checker(
            param,
            value,
            possible_answer[param],
            expected_type_description,
            expected_type_converted,
            nested_type_converted,
        )
        is_variable = type_check_result["is_variable"]
        if not type_check_result["valid"]:
            return type_check_result

        # It doesn't make sense to special handle dictionaries and list of dictionaries if the value is a variable.
        # We can just treat the variable as a string and use the normal flow.
        if not is_variable:
            # Special handle for dictionaries
            if expected_type_converted is dict:
                result = dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue

            # Special handle for list of dictionaries
            elif expected_type_converted is list and nested_type_converted is dict:
                result = list_dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue

            # Special handle for strings
            elif expected_type_converted is str:
                # We don't check for case sensitivity for string, as long as it's not a variable
                result = string_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue

            elif expected_type_converted is list:
                result = list_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue

        # Check if the value is within the possible answers
        if value not in possible_answer[param]:
            result["valid"] = False
            result["error"].append(f"Invalid value for parameter {param!r}: {value!r}. Expected one of {possible_answer[param]}.")
            result["error_type"] = "value_error:others"
            return result

    # Check for optional parameters not provided but allowed
    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            result["valid"] = False
            result["error"].append(f"Optional parameter {param!r} not provided and not marked as optional.")
            result["error_type"] = "simple_function_checker:missing_optional"
            return result

    return result


def multiple_function_checker(
    func_descriptions: list,
    model_output: list,
    possible_answers: list,
    language: str,
    model_name,
):
    if len(model_output) != len(possible_answers):
        return {
            "valid": False,
            "error": ["Wrong number of functions."],
            "error_type": "multiple_function_checker:wrong_count",
        }

    # possible_answers is a list of only one dictionary with only one key
    func_name_expected = list(possible_answers[0].keys())[0]
    func_description = find_description(func_descriptions, func_name_expected)
    return simple_function_checker(
        func_description,
        model_output[0],
        possible_answers[0],
        language,
        model_name,
    )


# ---- Benchmark ----


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read(raw: Path) -> Iterator[tuple[Case, Any]]:
    for cat, q_file, a_file in (
        ("simple", "BFCL_v3_simple.json", "possible_answer_simple.json"),
        ("multiple", "BFCL_v3_multiple.json", "possible_answer_multiple.json"),
    ):
        ans_by_id = {row["id"]: row["ground_truth"] for row in _read_jsonl(raw / a_file)}
        for row in _read_jsonl(raw / q_file):
            cid = str(row["id"])
            if cid not in ans_by_id:
                continue
            test_category = cid.rsplit("_", 1)[0]  # openai_completion.py::_pre_query_processing_prompting
            funcs = row["function"]
            yield generate.pair(
                cid,
                build_prompt(row["question"], funcs, test_category),
                {"ground_truth": ans_by_id[cid], "category": cat, "functions": funcs},
                group=cid,
                data={"category": cat, "functions": funcs},
            )


def check_response(text: str, functions: list, ground_truth: list, category: str) -> tuple[bool, bool]:
    """`ast_file_runner` for one entry: (decoded into `[{name: {param: value}}]`, `ast_checker` valid)."""
    try:
        decoded = default_decode_ast_prompting(text, "Python")
    except ScoringError:
        raise
    except Exception:  # upstream: "Invalid syntax. Failed to decode AST."
        return False, False
    if not is_function_calling_format_output(decoded):
        return False, False
    try:
        result = ast_checker(functions, decoded, ground_truth, "Python", category)
    except Exception as exc:
        raise ScoringError(f"bfcl: upstream's ast_checker raises on this response ({type(exc).__name__}: {exc}), aborting its run") from exc
    return True, bool(result["valid"])


def grade(case: Case, output: Mapping[str, Any] | None, answer: Mapping[str, Any]) -> dict[str, float]:
    del case
    text = output.get("text") if isinstance(output, Mapping) else None
    if "functions" not in answer:
        raise ScoringError("bfcl: answer key lacks the function descriptions; re-ingest bfcl")
    parsed, valid = check_response(
        strip_thinking(text) if isinstance(text, str) else "",
        answer["functions"],
        answer["ground_truth"],
        str(answer["category"]),
    )
    return {"score": float(valid), "ast_exact": float(valid), "parsed": float(parsed)}


def _first_option(options: Sequence[Any]) -> Any:
    return next(v for v in options if v != "")


def _gold_value(options: Sequence[Any]) -> Any:
    value = _first_option(options)
    if isinstance(value, dict):
        return {k: _first_option(v) for k, v in value.items() if any(o != "" for o in v)}
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        return [{k: _first_option(v) for k, v in d.items() if any(o != "" for o in v)} for d in value]
    return value


def gold_solver(answers: Mapping[str, Any]) -> Solver:
    """Reference solver answering in upstream's prompting format with the first allowed value of each parameter."""

    def _solve(case: Case, _root: Path) -> SolveResult:
        answer = answers[case.id]
        calls = []
        for spec in answer["ground_truth"]:
            fname, param_map = next(iter(spec.items()))
            if answer["category"] == "simple":
                # simple_function_checker looks the call up under the documented name, which a few ground truths
                # abbreviate (simple_363: `find_closest` for `restaurant_search.find_closest`).
                fname = answer["functions"][0]["name"]
            args = ", ".join(f"{p}={_gold_value(opts)!r}" for p, opts in param_map.items() if any(o != "" for o in opts))
            calls.append(f"{fname}({args})")
        return SolveResult(output={"text": "[" + ", ".join(calls) + "]"})

    return FunctionSolver(name="bfcl-gold", generate_fn=_solve)


def summary(cases: Sequence[Case], answers: Mapping[str, Any], records: Mapping[str, GradedRecord]) -> dict[str, float]:
    """Per-category accuracy (`ast_file_runner`); the headline is their unweighted mean, as eval_runner_helper averages categories."""
    by_cat: dict[str, list[float]] = {}
    for c in cases:
        by_cat.setdefault(str(answers[c.id]["category"]), []).append(float(records[c.id].metrics["ast_exact"]))
    return {k: sum(v) / len(v) for k, v in by_cat.items() if v}


SCORER_NOTE = (
    "BFCL v3 non-live `simple` and `multiple` (Python), scored as upstream scores a prompting model: "
    "default_decode_ast_prompting then ast_checker; the headline is the mean of the two category accuracies. "
    "Departures: (1) the system prompt is folded into the user turn (upstream's path for models without a system "
    "role); (2) <think> blocks are removed before decoding; (3) upstream eval()s arithmetic in arguments: literal "
    "arithmetic is computed here, an expression needing names or calls upstream would resolve, or a result too large to "
    "compute safely, is unmeasured; (4) a response on which ast_checker raises (upstream's run aborts) is unmeasured."
)

_BENCHMARK = generate.benchmark(
    "bfcl",
    read,
    grade_fn=grade,
    metric="ast_exact",
    area="Software and digital systems",
    mission="Select the right tool and emit a syntactically and semantically exact function call matching the schema.",
    sources=SOURCES,
    licence="Apache-2.0",
    heldout=0.75,
    summary=summary,
    scale=score.Scale(floor=0.0, ceiling=1.0),
    upstream=UpstreamPin(
        provenance=ProvenanceClass.UPSTREAM_DERIVED,
        repo=EVAL_REPO,
        commit=EVAL_COMMIT,
        dataset_revision=COMMIT,
        reviewed_at=EVAL_COMMIT,
        scorer_symbol="berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py::ast_checker",
    ),
    gold_solver=gold_solver,
)

BENCHMARK = dataclasses.replace(_BENCHMARK, scorer_note=SCORER_NOTE, grading_revision=GRADING_REVISION)
