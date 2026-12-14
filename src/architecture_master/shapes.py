"""Tensor contracts. An unknown dimension has a stable name, never a wildcard."""

import math
from collections import Counter
from typing import get_args

from .model import Node, Operation

Tensor = tuple[int | str, ...]

# An asterisk marks a required parameter. These names also drive the agent guide.
PARAMETERS = dict.fromkeys(get_args(Operation), "")
PARAMETERS.update(
    linear="out_features* in_features",
    gru="hidden_size* input_size",
    embedding="embedding_dim* num_embeddings",
    conv2d="out_channels* kernel_size* in_channels stride padding dilation groups",
    max_pool2d="kernel_size* stride padding dilation",
    avg_pool2d="kernel_size* stride padding",
    adaptive_avg_pool2d="output_size*",
    flatten="start_dim end_dim",
    reshape="shape*",
    permute="dims*",
    concat="dim*",
    softmax="dim",
    log_softmax="dim",
    scale="factor*",
    layer_norm="normalized_shape",
    rms_norm="normalized_shape",
    slice="dim* start* stop*",
    expand="dim* size*",
    select="dim* index*",
    batch_norm="num_features",
    dropout="p",
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def positive(value: object, key: str, minimum: int = 1) -> int:
    require(type(value) is int and value >= minimum, f"{key} must be an integer >= {minimum}")
    return value


def pair(value, key: str) -> tuple[int, int]:
    values = value if isinstance(value, list) else [value, value]
    require(len(values) == 2, f"{key} needs an integer or a pair")
    a, b = [positive(v, key, 0 if key == "padding" else 1) for v in values]
    return a, b


def axis(value, rank: int) -> int:
    require(type(value) is int and -rank <= value < rank, f"invalid axis {value} for rank {rank}")
    return value % rank


def volume(shape: Tensor) -> tuple[int, Counter]:
    return (
        math.prod(d for d in shape if isinstance(d, int)),
        Counter(d for d in shape if isinstance(d, str)),
    )


def spatial(node: Node, x: Tensor) -> Tensor:
    require(len(x) == 4, f"{node.op} needs [B,C,H,W], got {x}")
    batch, channels, height, width = x
    p = node.params
    if node.op == "adaptive_avg_pool2d":
        return (batch, channels, *pair(p["output_size"], "output_size"))
    conv = node.op == "conv2d"
    if conv:
        if "in_channels" in p:
            expected = positive(p["in_channels"], "in_channels")
            require(channels == expected, f"expected {expected} input channels, got {channels}")
        groups = positive(p.get("groups", 1), "groups")
        out = positive(p["out_channels"], "out_channels")
        require(
            isinstance(channels, int) and channels % groups == out % groups == 0,
            f"groups {groups} must divide channels {channels} and {out}",
        )
        channels = out
    kernel = pair(p["kernel_size"], "kernel_size")
    stride = pair(p.get("stride", 1 if conv else p["kernel_size"]), "stride")
    padding = pair(p.get("padding", 0), "padding")
    dilation = pair(p.get("dilation", 1), "dilation")
    sizes = []
    for n, k, s, pad, dil in zip((height, width), kernel, stride, padding, dilation):
        require(isinstance(n, int), "spatial inference needs numeric H and W")
        require(conv or pad <= k // 2, "pool padding exceeds half the kernel")
        size = (n + 2 * pad - dil * (k - 1) - 1) // s + 1
        require(size > 0, "kernel exceeds padded input")
        sizes.append(size)
    return (batch, channels, *sizes)


def infer(node: Node, inputs: list[Tensor]) -> Tensor:
    op, p = node.op, node.params
    spec = PARAMETERS[op].split()
    unknown = p.keys() - {name.rstrip("*") for name in spec}
    require(not unknown, f"unknown parameters {sorted(unknown)} for {op}")
    for name in spec:
        if name.endswith("*"):
            require(name[:-1] in p, f"{op} requires {name[:-1]}")
    if op in ("input", "custom"):
        require(node.shape is not None, f"{op} requires shape")
        if op == "input":
            require(not inputs, "input cannot have incoming edges")
        else:
            require(bool(inputs) and bool(node.label), "custom requires inputs and label")
        return tuple(node.shape)

    if op in ("add", "concat", "mul"):
        require(len(inputs) >= 2, f"{op} needs at least two inputs")
    else:
        count = 2 if op == "matmul" else 1
        require(len(inputs) == count, f"{op} needs {count} input(s), got {len(inputs)}")
    x = inputs[0]
    if op in ("add", "mul"):
        require(all(y == x for y in inputs), f"{op} requires identical shapes, got {inputs}")
    elif op in ("slice", "expand", "select"):
        d = axis(p["dim"], len(x))
        if op == "select":
            index = p["index"]
            # The first and last positions exist for any positive symbolic size.
            extent = x[d] if isinstance(x[d], int) else 1
            require(
                type(index) is int and -extent <= index < extent,
                f"index {index} cannot be verified for axis size {x[d]}",
            )
            return (*x[:d], *x[d + 1 :])
        if op == "expand":
            require(x[d] == 1, "expand requires a singleton axis")
            size = positive(p["size"], "size")
        else:
            start = positive(p["start"], "start", 0)
            stop = positive(p["stop"], "stop")
            require(
                isinstance(x[d], int) and start < stop <= x[d],
                "slice needs 0 <= start < stop <= axis size",
            )
            size = stop - start
        return (*x[:d], size, *x[d + 1 :])
    elif op == "rope":
        require(isinstance(x[-1], int) and x[-1] % 2 == 0, "rope requires an even numeric width")
    elif op == "concat":
        d = axis(p["dim"], len(x))
        require(
            all(
                len(y) == len(x)
                and y[:d] + y[d + 1 :] == x[:d] + x[d + 1 :]
                and isinstance(y[d], int)
                for y in inputs
            ),
            f"concat requires matching axes and numeric sizes on axis {d}, got {inputs}",
        )
        return (*x[:d], sum(y[d] for y in inputs), *x[d + 1 :])
    elif op == "matmul":
        y = inputs[1]
        require(
            len(x) >= 2 and len(y) >= 2 and x[:-2] == y[:-2] and x[-1] == y[-2],
            f"matmul needs matching batch and inner dimensions, got {x} @ {y}",
        )
        return (*x[:-1], y[-1])
    elif op == "gru":
        require(len(x) == 3, "gru expects [batch, time, features]")
        if "input_size" in p:
            require(
                x[-1] == positive(p["input_size"], "input_size"),
                f"gru input width mismatch for {x}",
            )
        return (*x[:-1], positive(p["hidden_size"], "hidden_size"))
    elif op == "linear":
        if "in_features" in p:
            expected = positive(p["in_features"], "in_features")
            require(x[-1] == expected, f"expected {expected} input features, got {x[-1]}")
        return (*x[:-1], positive(p["out_features"], "out_features"))
    elif op == "embedding":
        if "num_embeddings" in p:
            positive(p["num_embeddings"], "num_embeddings")
        return (*x, positive(p["embedding_dim"], "embedding_dim"))
    elif op in ("conv2d", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d"):
        return spatial(node, x)
    elif op == "permute":
        dims = p["dims"]
        require(isinstance(dims, list) and len(dims) == len(x), f"permute needs {len(x)} axes")
        order = [axis(a, len(x)) for a in dims]
        require(len(set(order)) == len(x), "duplicate axes in permutation")
        return tuple(x[a] for a in order)
    elif op == "reshape":
        target = p["shape"]
        require(
            isinstance(target, list) and 1 <= len(target) <= 16, "reshape needs 1–16 dimensions"
        )
        require(all(isinstance(d, str) or d > 0 for d in target), "dimensions must be positive")
        require(volume(x) == volume(target), f"reshape changes element count {x} -> {target}")
        return tuple(target)
    elif op == "flatten":
        a, b = axis(p.get("start_dim", 1), len(x)), axis(p.get("end_dim", -1), len(x))
        require(a <= b, "start_dim exceeds end_dim")
        if a == b:
            return x
        size, symbols = volume(x[a : b + 1])
        require(not symbols, "flatten needs numeric dimensions in the merged range")
        return (*x[:a], size, *x[b + 1 :])
    elif op == "batch_norm":
        require(len(x) >= 2, "batch_norm requires a channel dimension")
        if "num_features" in p:
            require(
                x[1] == positive(p["num_features"], "num_features"), f"channel mismatch for {x}"
            )
    elif op in ("layer_norm", "rms_norm") and "normalized_shape" in p:
        dims = p["normalized_shape"]
        dims = dims if isinstance(dims, list) else [dims]
        require(bool(dims) and x[-len(dims) :] == tuple(dims), f"normalized_shape mismatch for {x}")
    elif op in ("softmax", "log_softmax"):
        axis(p.get("dim", -1), len(x))
    elif op == "scale":
        require(isinstance(p["factor"], (int, float)), "factor must be numeric")
    elif op == "dropout":
        prob = p.get("p", 0.5)
        require(isinstance(prob, (int, float)) and 0 <= prob <= 1, "p must be between 0 and 1")
    return x
