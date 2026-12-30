"""Safe-ish local test runner for Python DSA solutions against JSON test cases."""

from typing import Any, Dict, List


def run_test_cases(code: str, func_name: str, test_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Execute submitted Python code in a restricted namespace and verify test cases."""
    safe_builtins = {
        "len": len, "range": range, "enumerate": enumerate, "min": min, "max": max,
        "sum": sum, "abs": abs, "sorted": sorted, "any": any, "all": all,
        "dict": dict, "list": list, "set": set, "tuple": tuple, "int": int,
        "str": str, "float": float, "bool": bool, "Exception": Exception,
        "__import__": __import__,
    }
    namespace: Dict[str, Any] = {"__builtins__": safe_builtins}

    try:
        exec(code, namespace)
    except Exception as exc:
        return {"passed_all": False, "results": [], "error": f"Execution error: {exc}"}

    fn = namespace.get(func_name)
    if not callable(fn):
        return {"passed_all": False, "results": [], "error": f"Function '{func_name}' not found."}

    results = []
    passed_all = True
    for idx, case in enumerate(test_cases, start=1):
        args = case["args"]
        expected = case["expected"]
        try:
            # Copy mutable args so student code cannot mutate subsequent cases
            import copy
            actual = fn(*copy.deepcopy(args))
            ok = actual == expected
        except Exception as exc:
            actual = f"Error: {exc}"
            ok = False
        if not ok:
            passed_all = False
        results.append({"case": idx, "passed": ok, "expected": expected, "actual": actual})

    return {"passed_all": passed_all, "results": results, "error": None}
