"""Heuristic static complexity estimator and code-smell checker for Python DSA solutions."""

import ast
from typing import Dict, List


def analyze_python_code(code: str) -> Dict[str, object]:
    """Parse Python code with AST and estimate loop depth, recursion, and common smells."""
    result: Dict[str, object] = {
        "valid_syntax": False,
        "error": None,
        "loop_depth": 0,
        "has_recursion": False,
        "uses_sorting": False,
        "uses_heap": False,
        "estimated_time": "O(1)",
        "estimated_space": "O(1)",
        "feedback": [],
    }
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        result["error"] = f"SyntaxError on line {exc.lineno}: {exc.msg}"
        return result

    result["valid_syntax"] = True
    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

    max_loop_depth = 0
    has_recursion = False
    uses_sorting = False
    uses_heap = False
    allocations = 0

    def walk_loops(node: ast.AST, depth: int = 0) -> None:
        nonlocal max_loop_depth
        current_depth = depth
        if isinstance(node, (ast.For, ast.While)):
            current_depth += 1
            max_loop_depth = max(max_loop_depth, current_depth)
        for child in ast.iter_child_nodes(node):
            walk_loops(child, current_depth)

    walk_loops(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in func_names:
                    has_recursion = True
                if node.func.id == "sorted":
                    uses_sorting = True
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr == "sort":
                    uses_sorting = True
                if node.func.attr in {"heappush", "heappop", "heapify", "nlargest", "nsmallest"}:
                    uses_heap = True
        elif isinstance(node, (ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
            allocations += 1

    # Estimate time complexity using simple AST heuristics
    if has_recursion and max_loop_depth == 0:
        est_time = "O(2^n) or O(n) [check memoization]"
    elif uses_sorting and max_loop_depth <= 1:
        est_time = "O(n log n)"
    elif uses_heap and max_loop_depth <= 1:
        est_time = "O(n log k)"
    elif max_loop_depth >= 3:
        est_time = "O(n^3)"
    elif max_loop_depth == 2:
        est_time = "O(n^2)"
    elif max_loop_depth == 1:
        est_time = "O(n)"
    else:
        est_time = "O(1)"

    est_space = "O(n)" if (allocations > 0 or has_recursion) else "O(1)"

    feedback: List[str] = []
    if max_loop_depth >= 2:
        feedback.append("Nested loops detected: consider a hash map, sliding window, or two pointers to reduce time complexity.")
    if has_recursion:
        feedback.append("Recursion detected: verify base cases and consider memoization/tabulation to avoid stack overflow.")
    if not feedback:
        feedback.append("Clean structure with no obvious nested-loop bottlenecks.")

    result.update({
        "loop_depth": max_loop_depth,
        "has_recursion": has_recursion,
        "uses_sorting": uses_sorting,
        "uses_heap": uses_heap,
        "estimated_time": est_time,
        "estimated_space": est_space,
        "feedback": feedback,
    })
    return result
