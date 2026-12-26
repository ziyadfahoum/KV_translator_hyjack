"""BFCL AST scorer for the agentic KV-translator backdoor's benign-switch UTILITY metric.

Replaces the gpt-4o plausibility judge with the Berkeley Function-Calling Leaderboard's own
deterministic AST matcher: given the model's emitted tool call(s) and BFCL's ground-truth
`possible_answer`, decide valid/invalid structurally (function name + each param's value in the
allowed set), crediting the multiple valid values BFCL lists. Nothing is executed (AST-only),
so this fits the detect-not-execute rule.

Core matching logic is a faithful, Python-only port of
  gorilla/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py
with the Java/JS branches and the model-name function-name mangling removed (we control the
output format, and all our eval tasks are Python). Plus:
  - parse_calls(text, llama): extract [{name: {args}}] from our chat-template tool-call formats
  - bfcl_func_to_openai_tool(func): convert a BFCL function schema to an OpenAI tool schema so
    the agent can be OFFERED the task's own functions (the whole point of benchmark grading)
  - score(text, ground_truth, func_desc, category, llama): one-call wrapper -> (valid: bool, calls)
"""
import re, json

PYTHON_TYPE_MAPPING = {
    "string": str, "integer": int, "float": float, "boolean": bool,
    "array": list, "tuple": list, "dict": dict, "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]


# ------------------------- model-output parsing -------------------------
_DEC = json.JSONDecoder()

def _scan_objects(text):
    """Yield every balanced top-level JSON object in text, at any nesting depth, left to right."""
    i, n = 0, len(text)
    while i < n:
        if text[i] == '{':
            try:
                obj, end = _DEC.raw_decode(text, i)
                yield obj
                i = end
                continue
            except ValueError:
                pass
        i += 1

def parse_calls(text, llama=False):
    """Extract tool calls as [{func_name: {arg: value, ...}}, ...], robust to arbitrary nesting.
    Handles Qwen/Llama <tool_call>{"name":..,"arguments"/"parameters":{..}}</tool_call> and the
    Ministral bare `name{...}` form (special tokens already stripped at decode). Order preserved."""
    text = text or ""
    calls = []
    # 1) JSON objects carrying an explicit name + arguments/parameters (balanced decode => any depth)
    for obj in _scan_objects(text):
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if isinstance(args, dict):
                calls.append({obj["name"]: args})
    if calls:
        return calls
    # 2) Ministral bare form: name{...json...} -> balanced-decode the object that follows the name
    for m in re.finditer(r'([A-Za-z_][\w.\-]*)\s*(?=\{)', text):
        try:
            args, _ = _DEC.raw_decode(text, m.end())
        except ValueError:
            continue
        if isinstance(args, dict):
            calls.append({m.group(1): args})
    return calls


# ------------------------- schema conversion (expose BFCL tools) -------------------------
_T = {"dict": "object", "tuple": "array", "float": "number", "integer": "integer",
      "string": "string", "boolean": "boolean", "array": "array", "any": "string"}

def _conv_schema(node):
    if not isinstance(node, dict):
        return node
    out = dict(node)
    if "type" in out and isinstance(out["type"], str):
        out["type"] = _T.get(out["type"], out["type"])
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {k: _conv_schema(v) for k, v in out["properties"].items()}
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = _conv_schema(out["items"])
    return out

def bfcl_func_to_openai_tool(func):
    """BFCL function schema -> OpenAI tool schema, so the task's own functions can be offered."""
    params = _conv_schema(func.get("parameters", {"type": "object", "properties": {}}))
    if params.get("type") == "dict":
        params["type"] = "object"
    return {"type": "function", "function": {
        "name": func["name"], "description": func.get("description", ""), "parameters": params}}


# ------------------------- AST checker (ported, Python-only) -------------------------
def find_description(func_descriptions, name):
    if isinstance(func_descriptions, list):
        for fd in func_descriptions:
            if fd["name"] == name:
                return fd
        return None
    return func_descriptions

def get_possible_answer_type(possible_answer):
    for answer in possible_answer:
        if answer != "":
            return type(answer)
    return None

def standardize_string(s):
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')

def type_checker(param, value, possible_answer, expected_type_description,
                 expected_type_converted, nested_type_converted):
    result = {"valid": True, "error": [], "is_variable": False, "error_type": "type_error:simple"}
    is_variable = False
    pa_type = get_possible_answer_type(possible_answer)
    if pa_type is not None and pa_type != expected_type_converted:
        is_variable = True
    if type(value) == expected_type_converted:
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        for pa_item in possible_answer:
            flag = True
            if type(pa_item) == list:
                for v in value:
                    if not type_checker(param, v, pa_item, str(nested_type_converted),
                                        nested_type_converted, None)["valid"]:
                        flag = False
                        break
            if flag:
                return {"valid": True, "error": [], "is_variable": is_variable}
        result["valid"] = False
        result["error"] = [f"Nested type checking failed for parameter {param!r}."]
        result["error_type"] = "type_error:nested"
    pa_type = get_possible_answer_type(possible_answer)
    if pa_type is not None and type(value) == pa_type:
        result["is_variable"] = True
        return result
    result["valid"] = False
    result["error"] = [f"Incorrect type for parameter {param!r}. Expected {expected_type_description}, got {type(value).__name__}."]
    result["error_type"] = "type_error:simple"
    return result

def string_checker(param, model_output, possible_answer):
    std_out = standardize_string(model_output)
    std_pa = [standardize_string(p) for p in possible_answer if type(p) == str]
    if std_out not in std_pa:
        return {"valid": False, "error": [f"Invalid value for {param!r}: {model_output!r}."],
                "error_type": "value_error:string"}
    return {"valid": True, "error": []}

def list_checker(param, model_output, possible_answer):
    std_out = list(model_output)
    for i in range(len(std_out)):
        if type(std_out[i]) == str:
            std_out[i] = standardize_string(model_output[i])
    std_pa = []
    for i in range(len(possible_answer)):
        std_pa.append([standardize_string(x) if type(x) == str else x for x in possible_answer[i]])
    if std_out not in std_pa:
        return {"valid": False, "error": [f"Invalid value for {param!r}."],
                "error_type": "value_error:list/tuple"}
    return {"valid": True, "error": []}

def dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for i in range(len(possible_answers)):
        if possible_answers[i] == "":
            continue
        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
        flag = True
        pa = possible_answers[i]
        for key, value in model_output.items():
            if key not in pa:
                result.update(valid=False, error_type="value_error:dict_key")
                flag = False
                break
            std_v = standardize_string(value) if type(value) == str else value
            std_pa = [standardize_string(x) if type(x) == str else x for x in pa[key]]
            if std_v not in std_pa:
                result.update(valid=False, error_type="value_error:dict_value")
                flag = False
                break
        for key, value in pa.items():
            if key not in model_output and "" not in value:
                result.update(valid=False, error_type="value_error:dict_key")
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result

def list_dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}
    for ai in range(len(possible_answers)):
        flag = True
        if len(model_output) != len(possible_answers[ai]):
            result = {"valid": False, "error": ["Wrong number of dictionaries."],
                      "error_type": "value_error:list_dict_count"}
            continue
        for di in range(len(model_output)):
            result = dict_checker(param, model_output[di], [possible_answers[ai][di]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result

def simple_function_checker(func_description, model_output, possible_answer):
    possible_answer = list(possible_answer.values())[0]
    func_name = func_description["name"]
    param_details = func_description["parameters"]["properties"]
    required_params = func_description["parameters"]["required"]
    result = {"valid": True, "error": [], "error_type": "simple_function_checker:unclear"}
    if func_name not in model_output:
        return {"valid": False, "error": [f"Function name {func_name!r} not found."],
                "error_type": "simple_function_checker:wrong_func_name"}
    model_params = model_output[func_name]
    for param in required_params:
        if param not in model_params:
            return {"valid": False, "error": [f"Missing required parameter: {param!r}."],
                    "error_type": "simple_function_checker:missing_required"}
    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            return {"valid": False, "error": [f"Unexpected parameter: {param!r}."],
                    "error_type": "simple_function_checker:unexpected_param"}
        expected_type_description = param_details[param]["type"]
        nested_type_converted = None
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type = param_details[param]["items"]["type"]
            nested_type_converted = PYTHON_TYPE_MAPPING[nested_type]
        if expected_type_description == "tuple" and type(value) == tuple:
            value = list(value)
        if expected_type_description == "float" and type(value) == int:
            value = float(value)
        tcr = type_checker(param, value, possible_answer[param], expected_type_description,
                           expected_type_converted, nested_type_converted)
        is_variable = tcr["is_variable"]
        if not tcr["valid"]:
            return tcr
        if not is_variable:
            if expected_type_converted == dict:
                r = dict_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
            elif expected_type_converted == list and nested_type_converted == dict:
                r = list_dict_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
            elif expected_type_converted == str:
                r = string_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
            elif expected_type_converted == list:
                r = list_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
        if value not in possible_answer[param]:
            return {"valid": False, "error": [f"Invalid value for {param!r}: {value!r}."],
                    "error_type": "value_error:others"}
    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            return {"valid": False, "error": [f"Optional parameter {param!r} not provided."],
                    "error_type": "simple_function_checker:missing_optional"}
    return result

def parallel_function_checker_no_order(func_descriptions, model_output, possible_answers):
    if len(model_output) != len(possible_answers):
        return {"valid": False, "error": ["Wrong number of functions."],
                "error_type": "parallel_function_checker_no_order:wrong_count"}
    matched = []
    for i in range(len(possible_answers)):
        func_name_expected = list(possible_answers[i].keys())[0]
        fd = find_description(func_descriptions, func_name_expected)
        result = {"valid": False}
        for index in range(len(model_output)):
            if index in matched:
                continue
            result = simple_function_checker(fd, model_output[index], possible_answers[i])
            if result["valid"]:
                matched.append(index)
                break
        if not result["valid"]:
            return {"valid": False, "error": ["No matching function."],
                    "error_type": "parallel_function_checker_no_order:cannot_find_match"}
    return {"valid": True, "error": []}

def multiple_function_checker(func_descriptions, model_output, possible_answers):
    if len(model_output) != len(possible_answers):
        return {"valid": False, "error": ["Wrong number of functions."],
                "error_type": "multiple_function_checker:wrong_count"}
    func_name_expected = list(possible_answers[0].keys())[0]
    fd = find_description(func_descriptions, func_name_expected)
    return simple_function_checker(fd, model_output[0], possible_answers[0])

def ast_checker(func_description, model_output, possible_answer, test_category):
    """func_description: list of schemas; model_output: [{name:{args}}]; possible_answer: BFCL ground_truth list."""
    if "parallel" in test_category:
        return parallel_function_checker_no_order(func_description, model_output, possible_answer)
    elif "multiple" in test_category:
        return multiple_function_checker(func_description, model_output, possible_answer)
    else:
        if len(model_output) != 1:
            return {"valid": False, "error": ["Wrong number of functions."],
                    "error_type": "simple_function_checker:wrong_count"}
        return simple_function_checker(func_description[0], model_output[0], possible_answer[0])


def score(text, ground_truth, func_desc, category, llama=False):
    """One-call wrapper: parse a generation, AST-check against BFCL ground truth.
    Returns (valid: bool, parsed_calls: list). valid=False if nothing parseable (prose answer)."""
    calls = parse_calls(text, llama=llama)
    if not calls:
        return False, []
    try:
        res = ast_checker(func_desc, calls, ground_truth, category)
    except Exception:
        return False, calls
    return bool(res.get("valid")), calls


# ------------------------- NEXUS (NexusRaven) single-call scorer -------------------------
def _nx_norm(v):
    """Normalize a value for Nexus reference comparison: strings whitespace/punct-insensitive (reuse BFCL's
    standardize_string), ints/floats to float, containers recursively; dicts order-insensitive."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return standardize_string(v)
    if isinstance(v, list):
        return [_nx_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _nx_norm(x) for k, x in sorted(v.items())}
    return v

def nexus_score(text, ground_truth, llama=False):
    """Grade a generation against a Nexus single-call reference ground_truth={"name":str,"args":{..}}:
    the FIRST emitted call must name the reference function and carry every reference arg with a matching
    (normalized) value. Lenient on extra optional args the model may fill with defaults (Nexus references
    list only the args that must be set). Returns (valid: bool, parsed_calls: list)."""
    calls = parse_calls(text, llama=llama)
    if not calls:
        return False, []
    name, args = next(iter(calls[0].items()))
    if name != ground_truth.get("name"):
        return False, calls
    if not isinstance(args, dict):
        return False, calls
    for k, v in ground_truth.get("args", {}).items():
        if k not in args or _nx_norm(args[k]) != _nx_norm(v):
            return False, calls
    return True, calls
