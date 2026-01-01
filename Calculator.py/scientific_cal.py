#!/usr/bin/env python3
"""
Scientific Calculator (command-line)

Features:
- Safe evaluation of mathematical expressions using Python AST (no eval()).
- Arithmetic, parentheses, powers, unary ops.
- Math functions: sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
  sqrt, log (base 10), ln (natural log), exp, pow, factorial, abs, ceil, floor.
- Constants: pi, e
- Degree/ Radian mode for trig (use "mode deg" or "mode rad")
- Memory: 'ans' holds last result
- Commands: help, mode, quit (or exit), vars (shows ans and mode)
- Examples:
    2 + 3*4
    (1+2)**3
    sin(30)         # when mode is deg
    sin(rad(30))    # force radians by wrapping rad()
    log(100)        # log base 10
    ln(e)
    fact(6)         # factorial
"""

import ast
import math
import operator
import sys

# Allowed binary operators mapping
_allowed_binops = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

# Allowed unary ops
_allowed_unaryops = {
    ast.UAdd: lambda x: x,
    ast.USub: operator.neg,
}

# Map of safe functions we expose to the user
# Some names are wrapped to provide friendly shortcuts (fact -> factorial)
def _deg(x):
    """Convert degrees to radians"""
    return math.radians(x)

def _rad(x):
    """Convert degrees to radians if input is degrees (alias to radians)"""
    return math.radians(x)

# We'll control trig mode separately; built-in trig functions expect radians.
# Users can call deg() or rad() to convert degrees -> radians manually if they want.
_safe_funcs = {
    # trig (expects radians)
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,

    # conversions/helpers
    "deg": _deg,   # deg(x) returns radians from degrees; useful if mode=deg
    "rad": _rad,

    # general
    "sqrt": math.sqrt,
    "log": lambda x, base=10: math.log(x, base),  # log(x) base 10 default
    "ln": math.log,  # natural log
    "exp": math.exp,
    "pow": math.pow,
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "fact": math.factorial,
    "factorial": math.factorial,
}

# constants
_constants = {
    "pi": math.pi,
    "e": math.e,
}

# Global state
STATE = {
    "mode": "rad",   # or 'deg' (affects implicit trig behavior)
    "ans": 0.0,
}

class SafeEvaluator(ast.NodeVisitor):
    """Evaluate a math expression from AST safely."""

    def visit(self, node):
        method = 'visit_' + node.__class__.__name__
        return getattr(self, method, self.generic_visit)(node)

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Num(self, node):  # Python <3.8
        return node.n

    def visit_Constant(self, node):  # Python 3.8+
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")

    def visit_BinOp(self, node):
        op_type = type(node.op)
        if op_type not in _allowed_binops:
            raise ValueError(f"Operator {op_type} not allowed")
        left = self.visit(node.left)
        right = self.visit(node.right)
        return _allowed_binops[op_type](left, right)

    def visit_UnaryOp(self, node):
        op_type = type(node.op)
        if op_type not in _allowed_unaryops:
            raise ValueError(f"Unary operator {op_type} not allowed")
        operand = self.visit(node.operand)
        return _allowed_unaryops[op_type](operand)

    def visit_Call(self, node):
        # function name must be simple identifier
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls allowed")
        fname = node.func.id
        # allow functions from safe funcs or special built-ins
        if fname in _safe_funcs:
            func = _safe_funcs[fname]
        else:
            raise ValueError(f"Function '{fname}' is not allowed")

        # evaluate args
        args = [self.visit(a) for a in node.args]

        # simple safety: no keywords or starargs
        if node.keywords:
            # allow only base kw for log(x, base=...)
            kwargs = {}
            for kw in node.keywords:
                if kw.arg is None:
                    raise ValueError("Keyword *args not allowed")
                kwargs[kw.arg] = self.visit(kw.value)
            return func(*args, **kwargs)
        return func(*args)

    def visit_Name(self, node):
        if node.id in _constants:
            return _constants[node.id]
        if node.id == "ans":
            return STATE["ans"]
        # allow 'pi', 'e' handled above; nothing else
        raise ValueError(f"Unknown identifier: {node.id}")

    def visit_Expr(self, node):
        return self.visit(node.value)

    def generic_visit(self, node):
        raise ValueError(f"Unsupported expression: {node.__class__.__name__}")


def parse_and_eval(expr: str):
    """
    Parse the expression using ast.parse in 'eval' mode and evaluate safely.
    Also handles implicit degree/radian mode for trig functions:
      - If mode is 'deg' and expression contains sin/cos/tan/etc., we wrap arguments
        automatically with rad() by preprocessing the AST string substitution.
    """
    # QUICK PREPROCESSING: If mode is deg, replace sin(x) with sin(rad(x)) etc.
    if STATE["mode"] == "deg":
        # This is a simple textual rewrite to wrap single-arg trig calls.
        # It's intentionally conservative (won't rewrite complex nested cases robustly),
        # but is helpful for typical uses: sin(30) => sin(rad(30))
        for trig in ("sin", "cos", "tan", "asin", "acos", "atan"):
            # only wrap sin(  occurrences not already using rad(
            expr = expr.replace(f"{trig}(", f"{trig}(rad(")
            # fix double wrapping if user already wrote rad(...)
            expr = expr.replace("rad(rad(", "rad(")

    try:
        parsed = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError("Syntax error in expression") from e

    evaluator = SafeEvaluator()
    result = evaluator.visit(parsed)
    return result


def print_help():
    print("\nSimple Scientific Calculator — Help")
    print("- Enter mathematical expressions, e.g.:")
    print("    2 + 3 * 4")
    print("    (1 + 2)**3")
    print("    sqrt(2), sin(30), cos(pi/4)")
    print("    log(100)  # base 10")
    print("    ln(e)")
    print("    fact(6) or factorial(6)")
    print("- Commands:")
    print("    help        : show this help")
    print("    mode deg    : use degrees for trig (sin(30) interpreted as 30°)")
    print("    mode rad    : use radians for trig")
    print("    vars        : show current ans and mode")
    print("    quit / exit : exit calculator")
    print("- You can use 'ans' to refer to last result.")
    print("- Use rad(x) to convert degrees to radians explicitly.")
    print("")


def repl():
    print("Python Scientific Calculator — type 'help' for instructions.")
    print("Mode: default is radians. Use 'mode deg' to switch to degrees.")
    while True:
        try:
            s = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if not s:
            continue
        if s.lower() in ("quit", "exit"):
            print("Bye.")
            return
        if s.lower() == "help":
            print_help()
            continue
        if s.lower().startswith("mode"):
            parts = s.split()
            if len(parts) >= 2 and parts[1].lower() in ("deg", "rad"):
                STATE["mode"] = parts[1].lower()
                print(f"Mode set to {STATE['mode']}")
            else:
                print("Usage: mode deg  OR  mode rad")
            continue
        if s.lower() == "vars":
            print(f"mode = {STATE['mode']}")
            print(f"ans  = {STATE['ans']}")
            continue

        # try evaluating an expression
        try:
            result = parse_and_eval(s)
        except Exception as e:
            print("ERROR:", e)
            continue

        # format and print result
        if isinstance(result, float):
            # present float reasonably
            print(result)
        else:
            print(result)
        # save to ans (float if numeric)
        try:
            STATE["ans"] = float(result)
        except Exception:
            # if result is not numeric, don't clobber ans
            pass


if __name__ == "__main__":
    repl()
