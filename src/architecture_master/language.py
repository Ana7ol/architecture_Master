"""Read .arch diagrams as declarations. Never evaluate or import the source."""

import ast
from pathlib import Path

from .graph import analyze
from .model import Architecture, Block, Node
from .shapes import PARAMETERS, require

EXAMPLE = """model("Residual network")
x = input([B, 64])
with block("layer", "Residual layer", repeat=3):
    h = linear(x, out_features=64)
    y = add(x, h, expect=[B, 64])
"""


def _check(node: ast.AST, condition: bool, message: str):
    require(condition, f"Line {node.lineno}: {message}")


def _literal(node: ast.expr, *, dimension=False):
    if isinstance(node, ast.Constant) and type(node.value) in (str, int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        arg = node.operand
        if isinstance(arg, ast.Constant) and type(arg.value) in (int, float):
            return -arg.value
    if dimension and isinstance(node, ast.Name):
        return node.id
    if not dimension and isinstance(node, ast.List):
        return [_literal(item, dimension=True) for item in node.elts]
    raise ValueError(f"Line {node.lineno}: expected a number, string or dimension list")


def _call(expr: ast.expr, name=None, count=None):
    _check(
        expr,
        isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name),
        "expected a declaration or tensor operation",
    )
    if name:
        _check(
            expr,
            expr.func.id == name and len(expr.args) == count,
            f"expected {name} with {count} positional argument(s)",
        )
    keywords = {}
    for kw in expr.keywords:
        _check(kw, kw.arg is not None and kw.arg not in keywords, "invalid or duplicate keyword")
        keywords[kw.arg] = _literal(kw.value)
    return expr.func.id, expr.args, keywords


class _Compiler:
    def __init__(self):
        self.nodes = []
        self.lines = {}
        self.blocks = {}
        self.templates = {}
        self.used = set()

    def template(self, stmt: ast.FunctionDef):
        args = stmt.args
        _check(
            stmt,
            not stmt.decorator_list
            and not stmt.returns
            and not getattr(stmt, "type_params", None)
            and len(args.args) == 1
            and not args.args[0].annotation
            and not (
                args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or args.defaults
            ),
            "templates require one plain tensor parameter",
        )
        last = stmt.body[-1]
        _check(
            last,
            len(stmt.body) >= 2
            and isinstance(last, ast.Return)
            and isinstance(last.value, ast.Name),
            "end template with return tensor",
        )
        _check(
            stmt,
            stmt.name not in self.templates
            and stmt.name not in PARAMETERS
            and stmt.name not in {"model", "block"},
            "duplicate or reserved template name",
        )
        self.templates[stmt.name] = (args.args[0].arg, stmt.body[:-1], last.value.id)

    def block(self, expr, path, key, label, options):
        _check(expr, isinstance(key, str) and "/" not in key, "expected one block identifier")
        child = f"{path}/{key}" if path else key
        _check(
            expr,
            child not in self.blocks and len(self.blocks) < 256,
            "duplicate or excessive blocks",
        )
        self.blocks[child] = Block.model_validate({"label": label, **options})
        return child

    def statements(self, body, names, path="", evidence=None, prefix="", result=None):
        for stmt in body:
            if isinstance(stmt, ast.With):
                _check(
                    stmt,
                    len(stmt.items) == 1 and not stmt.items[0].optional_vars,
                    "expected one block",
                )
                _, args, options = _call(stmt.items[0].context_expr, "block", 2)
                note = options.pop("evidence", evidence)
                _check(stmt, "label" not in options, "block label already specified")
                if "state" in options:
                    state = options["state"]
                    _check(stmt, isinstance(state, str) and state in names, "unknown block state")
                    options["state"] = names[state]
                child = self.block(stmt, path, _literal(args[0]), _literal(args[1]), options)
                self.statements(stmt.body, names, child, note, prefix, result)
                continue
            _check(
                stmt,
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name),
                "expected tensor = operation(...) or with block(...)",
            )
            name = stmt.targets[0].id
            _check(stmt, name not in names, f"duplicate tensor {name}")
            key = prefix if name == result else f"{prefix}_{name}" if prefix else name
            op, args, options = _call(stmt.value)
            shape = options.pop("expect", None)
            label = options.pop("label", None)
            note = options.pop("evidence", evidence)
            if op == "input":
                _check(stmt, len(args) == 1 and shape is None, "use input([B, ...])")
                shape, args = _literal(args[0]), []
            if op == "custom":
                _check(stmt, "shape" in options and shape is None, "custom needs an explicit shape")
                shape = options.pop("shape")
            inputs = []
            for arg in args:
                _check(
                    arg,
                    isinstance(arg, ast.Name) and arg.id in names,
                    "expected a previously declared tensor",
                )
                inputs.append(names[arg.id])
            if op in self.templates:
                _check(
                    stmt,
                    not prefix and len(inputs) == 1 and not options and shape is None,
                    "use template(tensor, label=...) outside other templates",
                )
                param, template, output = self.templates[op]
                child = self.block(stmt, path, key, op if label is None else label, {})
                local = {param: inputs[0]}
                self.statements(template, local, child, note, key, output)
                _check(
                    stmt,
                    local.get(output) == key and output != param,
                    "return a tensor created in the template",
                )
                self.used.add(op)
            else:
                _check(stmt, op in PARAMETERS, f"unknown operation {op}")
                _check(
                    stmt,
                    key not in self.lines and len(self.nodes) < 512,
                    "duplicate or excessive tensors",
                )
                self.nodes.append(
                    Node(
                        id=key,
                        op=op,
                        params=options,
                        inputs=inputs,
                        block=path or None,
                        shape=shape,
                        label=label,
                        evidence=note,
                    )
                )
                self.lines[key] = stmt.lineno
            names[name] = key


def compile_arch(source: str) -> Architecture:
    """Compile and validate a bounded declarative .arch string, including all tensor shapes."""
    require(len(source.encode("utf-8")) <= 262144, ".arch source exceeds 256 KiB")
    try:
        body = ast.parse(source).body
    except SyntaxError as exc:
        raise ValueError(f"Line {exc.lineno}: {exc.msg}") from None
    except (RecursionError, OverflowError) as exc:
        raise ValueError("Expression is too deeply nested") from exc
    require(bool(body) and isinstance(body[0], ast.Expr), 'Start with model("Name")')
    _, args, metadata = _call(body[0].value, "model", 1)
    _check(body[0], metadata.keys() <= {"description", "source"}, "unknown model option")
    compiler = _Compiler()
    index = 1
    while index < len(body) and isinstance(body[index], ast.FunctionDef):
        compiler.template(body[index])
        index += 1
    compiler.statements(body[index:], {})
    require(compiler.templates.keys() == compiler.used, "unused template")
    graph = Architecture(
        name=_literal(args[0]), nodes=compiler.nodes, blocks=compiler.blocks, **metadata
    )
    try:
        analyze(graph)
    except ValueError as exc:
        line = compiler.lines.get(str(exc).partition(":")[0])
        if line:
            raise ValueError(f"Line {line}: {exc}") from exc
        raise
    return graph


def load_graph(path: str | Path) -> Architecture:
    """Read an editable JSON graph or compile a diagram in the .arch language."""
    path = Path(path)
    if path.suffix.lower() == ".arch":
        require(
            path.is_file() and path.stat().st_size <= 262144, "expected an .arch file up to 256 KiB"
        )
        return compile_arch(path.read_text(encoding="utf-8-sig"))
    require(
        path.suffix.lower() == ".json" and path.is_file() and path.stat().st_size <= 4194304,
        "expected an existing .json graph up to 4 MiB or .arch file up to 256 KiB",
    )
    return Architecture.model_validate_json(path.read_bytes())
