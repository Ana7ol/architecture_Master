"""Static translation of a straight-line, single-input torch.nn.Module.forward."""

import ast
import re

from .torch_import import _LAYERS, _constructor, _layer, _literal

_FUNCTIONS = {
    "relu": "ReLU",
    "silu": "SiLU",
    "gelu": "GELU",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "softmax": "Softmax",
    "log_softmax": "LogSoftmax",
    "flatten": "Flatten",
    "avg_pool2d": "AvgPool2d",
    "max_pool2d": "MaxPool2d",
    "adaptive_avg_pool2d": "AdaptiveAvgPool2d",
}


def _qualified(expr, aliases):
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id, expr.id)
    if isinstance(expr, ast.Attribute):
        return f"{_qualified(expr.value, aliases)}.{expr.attr}"
    return ""


def _assignment(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return stmt.targets[0], stmt.value
    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        return stmt.target, stmt.value
    return None, None


def _body(method):
    statements = method.body
    if ast.get_docstring(method) is not None:
        statements = statements[1:]
    return statements


def _unsupported(node, reason):
    raise ValueError(f"Line {node.lineno}: unsupported {reason} ({type(node).__name__})")


class _Importer:
    def __init__(self, tree, filename):
        self.filename = str(filename)
        self.aliases = {"nn": "torch.nn", "F": "torch.nn.functional"}
        self.classes = {}
        self.blocks = {}
        self.nodes = []
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for item in stmt.names:
                    if item.asname:
                        self.aliases[item.asname] = item.name
            elif isinstance(stmt, ast.ImportFrom):
                for item in stmt.names:
                    self.aliases[item.asname or item.name] = f"{stmt.module}.{item.name}"
            elif isinstance(stmt, ast.ClassDef):
                if stmt.name in self.classes:
                    _unsupported(stmt, f"duplicate class {stmt.name}")
                self.classes[stmt.name] = stmt

    def emit(self, op, inputs, params, label, call, block, definition=None):
        if len(self.nodes) >= 512:
            raise ValueError("Expanded forward graph exceeds 512 nodes")
        key = f"{op}_{len(self.nodes)}"
        evidence = f"{self.filename}:{call.lineno}"
        if definition:
            evidence += f" (layer defined at line {definition.lineno})"
        self.nodes.append(
            {
                "id": key,
                "op": op,
                "inputs": inputs,
                "params": params,
                "label": label,
                "evidence": evidence,
                "block": block or None,
            }
        )
        return key

    def layer(self, constructor, name, x, call, parent, stack):
        if not isinstance(constructor, ast.Call):
            _unsupported(constructor, "layer expression")
        kind = _constructor(constructor.func, self.aliases)
        if kind in _LAYERS:
            op, params = _layer(constructor, kind)
            return self.emit(op, [x], params, f"{name} · {kind}", call, parent, constructor)
        child = constructor.func.id if isinstance(constructor.func, ast.Name) else None
        if kind != "Sequential" and child not in self.classes:
            _unsupported(constructor, f"layer {kind or child or name}")
        # A reused module still has one invocation per call site in the dataflow.
        path = f"{parent}/{name}" if parent else name
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", name):
            _unsupported(constructor, f"block name {name}")
        block = path
        i = 1
        while block in self.blocks:
            i += 1
            block = f"{path}_{i}"
        if len(self.blocks) >= 256 or len(block) > 160:
            raise ValueError("Module expansion exceeds block count or path limit")
        self.blocks[block] = {"label": name.replace("_", " ").capitalize()}
        if kind == "Sequential":
            if not constructor.args or constructor.keywords:
                _unsupported(constructor, "Sequential arguments")
            for j, layer in enumerate(constructor.args, 1):
                x = self.layer(layer, f"layer_{j}", x, call, block, stack)
            return x
        if constructor.args or constructor.keywords:
            _unsupported(constructor, "custom module arguments")
        return self.module(child, x, block, stack)

    def module(self, name, x, block, stack):
        cls = self.classes.get(name)
        if cls is None or not any(_constructor(b, self.aliases) == "Module" for b in cls.bases):
            raise ValueError(f"Expected a torch.nn.Module class named {name}")
        if name in stack:
            _unsupported(cls, f"recursive module {name}")
        stack = (*stack, name)
        methods = {s.name: s for s in cls.body if isinstance(s, ast.FunctionDef)}
        attrs = {}
        if "__init__" in methods:
            for stmt in _body(methods["__init__"]):
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    fn = stmt.value.func
                    if (
                        isinstance(fn, ast.Attribute)
                        and fn.attr == "__init__"
                        and isinstance(fn.value, ast.Call)
                        and _qualified(fn.value.func, {}) == "super"
                    ):
                        continue
                target, value = _assignment(stmt)
                if isinstance(target, ast.Attribute) and _qualified(target.value, {}) == "self":
                    attrs[target.attr] = value
                elif not isinstance(stmt, ast.Pass):
                    _unsupported(stmt, "control flow or statement in __init__")
        fwd = methods.get("forward")
        if not fwd:
            _unsupported(cls, "module without forward")
        args = fwd.args
        if (
            len(args.args) != 2
            or args.args[0].arg != "self"
            or args.posonlyargs
            or args.kwonlyargs
            or args.vararg
            or args.kwarg
        ):
            _unsupported(fwd, "signature, expected forward(self, x)")
        if not block:
            self.nodes[0]["evidence"] = f"{self.filename}:{fwd.lineno} (caller-supplied shape)"
        env = {args.args[1].arg: x}

        def expr(node):
            if isinstance(node, ast.Name) and node.id in env:
                return env[node.id]
            if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.MatMult, ast.Mult)
            ):
                op = {ast.Add: "add", ast.MatMult: "matmul", ast.Mult: "mul"}[type(node.op)]
                return self.emit(
                    op, [expr(node.left), expr(node.right)], {}, op.capitalize(), node, block
                )
            if not isinstance(node, ast.Call):
                _unsupported(node, "forward expression")
            fn = node.func
            path = _qualified(fn, self.aliases)
            prefix, _, func = path.rpartition(".")
            values = node.args
            if prefix == "self":
                if func not in attrs or len(values) != 1 or node.keywords:
                    _unsupported(node, f"call to {path}")
                return self.layer(attrs[func], func, expr(values[0]), node, block, stack)
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr
                in {"flatten", "relu", "sigmoid", "tanh", "softmax", "log_softmax", "permute"}
                and prefix not in {"torch", "torch.nn.functional"}
            ):
                func = fn.attr
                values = [fn.value, *values]
            elif prefix not in {"torch", "torch.nn.functional"}:
                _unsupported(node, f"function {path}")
            if func in {"add", "matmul", "mul"} and len(values) == 2 and not node.keywords:
                return self.emit(func, list(map(expr, values)), {}, func.capitalize(), node, block)
            if (
                func in {"cat", "concat"}
                and values
                and isinstance(values[0], (ast.List, ast.Tuple))
            ):
                if len(values) + len(node.keywords) > 2 or any(
                    k.arg != "dim" for k in node.keywords
                ):
                    _unsupported(node, "concatenation arguments")
                dim = (
                    _literal(values[1])
                    if len(values) == 2
                    else _literal(node.keywords[0].value)
                    if node.keywords
                    else 0
                )
                return self.emit(
                    "concat",
                    list(map(expr, values[0].elts)),
                    {"dim": dim},
                    "Concatenate",
                    node,
                    block,
                )
            if func == "permute" and len(values) >= 2 and not node.keywords:
                dims = [_literal(v) for v in values[1:]]
                if len(dims) == 1 and isinstance(dims[0], list):
                    dims = dims[0]
                return self.emit(
                    "permute", [expr(values[0])], {"dims": dims}, "Permute", node, block
                )
            if func not in _FUNCTIONS or not values:
                _unsupported(node, f"function {path}")
            spec = ast.copy_location(
                ast.Call(func=fn, args=values[1:], keywords=node.keywords), node
            )
            kind = _FUNCTIONS[func]
            op, params = _layer(spec, kind)
            if op == "flatten":
                params.setdefault("start_dim", 0)  # torch.flatten differs from nn.Flatten
            return self.emit(op, [expr(values[0])], params, kind, node, block)

        statements = _body(fwd)
        for i, stmt in enumerate(statements):
            target, value = _assignment(stmt)
            if isinstance(target, ast.Name):
                env[target.id] = expr(value)
            elif isinstance(stmt, ast.Return) and stmt.value and i == len(statements) - 1:
                result = expr(stmt.value)
                if block and result == x:
                    return self.emit("identity", [x], {}, "Identity", stmt, block)
                return result
            else:
                _unsupported(stmt, "control flow or statement in forward")
        _unsupported(fwd, "forward without a final return")


def import_module(
    source: str, class_name: str, input_shape: list[int | str], *, filename: str = "model.py"
) -> dict:
    """Read one literal nn.Module and same-file children without executing any Python."""
    if len(source.encode("utf-8")) > 2 * 1024**2:
        raise ValueError("Python source exceeds 2 MiB")
    try:
        importer = _Importer(ast.parse(source), filename)
        importer.nodes.append({"id": "x", "op": "input", "shape": list(input_shape)})
        result = importer.module(class_name, "x", "", ())
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"Cannot parse module {filename}: {exc}") from exc
    # Only the returned tensor and its dependencies are part of the output graph.
    used = {result}
    blocks = set()
    for node in reversed(importer.nodes):
        if node["id"] in used:
            used.update(node.get("inputs", []))
            path = node.get("block")
            while path:
                blocks.add(path)
                path = path.rpartition("/")[0]
    return {
        "name": class_name,
        "source": str(filename),
        "nodes": [node for node in importer.nodes if node["id"] in used],
        "blocks": {b: v for b, v in importer.blocks.items() if b in blocks},
    }
