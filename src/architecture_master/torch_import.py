"""Static subset of torch.nn.Sequential. Never import or execute the supplied module."""

import ast
from math import isfinite

# The first string lists required constructor parameters, the second optional ones.
# Keep positional ordering explicit so a new operator cannot shift existing arguments.
_LAYERS = {
    "Conv2d": (
        "conv2d",
        "in_channels out_channels kernel_size",
        "stride padding dilation groups bias padding_mode",
    ),
    "MaxPool2d": ("max_pool2d", "kernel_size", "stride padding dilation return_indices ceil_mode"),
    "AvgPool2d": ("avg_pool2d", "kernel_size", "stride padding ceil_mode count_include_pad"),
    "AdaptiveAvgPool2d": ("adaptive_avg_pool2d", "output_size", ""),
    "Flatten": ("flatten", "", "start_dim end_dim"),
    "Linear": ("linear", "in_features out_features", "bias"),
    "LayerNorm": ("layer_norm", "normalized_shape", "eps elementwise_affine bias"),
    "ReLU": ("relu", "", "inplace"),
    "SiLU": ("silu", "", "inplace"),
    "RMSNorm": ("rms_norm", "normalized_shape", "eps elementwise_affine"),
    "GELU": ("gelu", "", "approximate"),
    "Sigmoid": ("sigmoid", "", ""),
    "Tanh": ("tanh", "", ""),
    "Softmax": ("softmax", "dim", ""),
    "LogSoftmax": ("log_softmax", "dim", ""),
    "Dropout": ("dropout", "", "p inplace"),
    "Identity": ("identity", "", ""),
    **{
        f"BatchNorm{rank}d": (
            "batch_norm",
            "num_features",
            "eps momentum affine track_running_stats",
        )
        for rank in (1, 2, 3)
    },
}

# Accepted literal settings that do not alter output dimensions.
_NON_SHAPE = {
    "bias",
    "padding_mode",
    "count_include_pad",
    "eps",
    "momentum",
    "affine",
    "track_running_stats",
    "elementwise_affine",
    "inplace",
    "approximate",
}


def _literal(node: ast.expr):
    if isinstance(node, ast.Constant):
        value = node.value
        if (
            value is None
            or isinstance(value, (str, int))
            or (isinstance(value, float) and isfinite(value))
        ):
            return value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = node.operand
        if isinstance(operand, ast.Constant) and type(operand.value) is int:
            return -operand.value
    elif isinstance(node, (ast.List, ast.Tuple)) and all(
        isinstance(v, ast.Constant) and type(v.value) is int for v in node.elts
    ):
        return [v.value for v in node.elts]
    raise ValueError(f"Line {node.lineno}: use a literal argument")


def _constructor(fn: ast.expr, aliases: dict[str, str]) -> str | None:
    parts = []
    while isinstance(fn, ast.Attribute):
        parts.append(fn.attr)
        fn = fn.value
    if not isinstance(fn, ast.Name):
        return None
    path = ".".join([aliases.get(fn.id, fn.id), *reversed(parts)])
    prefix, _, name = path.rpartition(".")
    return name if prefix == "torch.nn" else None


def _layer(call: ast.Call, cls: str) -> tuple[str, dict]:
    op, required, optional = _LAYERS[cls]
    names = required.split() + optional.split()
    where = f"Line {call.lineno}, {cls}"
    if len(call.args) > len(names):
        raise ValueError(f"{where}: too many positional arguments")
    params = {name: _literal(arg) for name, arg in zip(names, call.args)}
    for kw in call.keywords:
        if kw.arg not in names or kw.arg in params:
            raise ValueError(f"{where}: unsupported or duplicate argument {kw.arg or '**kwargs'}")
        params[kw.arg] = _literal(kw.value)
    for key in required.split():
        if key not in params:
            raise ValueError(f"{where}: missing {key}")
    for key in ("ceil_mode", "return_indices"):
        if params.pop(key, False) is not False:
            raise ValueError(f"{where}: only {key}=False is supported")
    if cls in ("MaxPool2d", "AvgPool2d") and params.get("stride") is None:
        params["stride"] = params["kernel_size"]
    if cls == "LayerNorm" and type(params["normalized_shape"]) is int:
        params["normalized_shape"] = [params["normalized_shape"]]
    params = {k: v for k, v in params.items() if k not in _NON_SHAPE}
    for key, value in params.items():
        if type(value) not in (int, float, list):
            raise ValueError(f"{where}: {key} needs a number or a list of integers")
    return op, params


def import_sequential(source: str, input_shape: list[int | str], name: str = "Sequential") -> dict:
    """Translate a single literal torch.nn.Sequential into a graph for analyze()."""
    if len(source.encode("utf-8")) > 2 * 1024**2:
        raise ValueError("Python source exceeds 2 MiB. Extract the Sequential block.")
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError(f"Cannot parse Python source: {exc}") from exc

    aliases = {"nn": "torch.nn"}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for item in stmt.names:
                if item.asname:
                    aliases[item.asname] = item.name
        elif isinstance(stmt, ast.ImportFrom):
            for item in stmt.names:
                aliases[item.asname or item.name] = f"{stmt.module}.{item.name}"
    chains = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _constructor(node.func, aliases) == "Sequential"
    ]
    if len(chains) != 1:
        raise ValueError(f"Expected one torch.nn.Sequential constructor, found {len(chains)}")
    chain = chains[0]
    if not chain.args or chain.keywords:
        raise ValueError(f"Line {chain.lineno}: pass layers directly to nn.Sequential")
    nodes = [
        {"id": "x", "op": "input", "shape": list(input_shape), "evidence": "Caller-supplied shape"}
    ]
    for i, call in enumerate(chain.args, 1):
        cls = _constructor(call.func, aliases) if isinstance(call, ast.Call) else None
        if cls not in _LAYERS:
            raise ValueError(
                f"Line {call.lineno}: unsupported layer {cls or 'expression'}. "
                "Use literal torch.nn layers or describe the operation in the graph."
            )
        op, params = _layer(call, cls)
        nodes.append(
            {
                "id": f"{op}_{i}",
                "op": op,
                "label": cls,
                "inputs": [nodes[-1]["id"]],
                "params": params,
                "evidence": f"Python line {call.lineno}",
            }
        )
    return {"name": name, "nodes": nodes}
