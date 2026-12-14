"""Small JSON vocabulary shared by the library, CLI and MCP tools."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$", max_length=64)]
BlockPath = Annotated[
    str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]*(/[a-zA-Z][a-zA-Z0-9_]*)*$", max_length=160)
]
Dim = Annotated[int, Field(gt=0)] | Identifier
Shape = Annotated[list[Dim], Field(min_length=1, max_length=16)]
Label = Annotated[str, Field(min_length=1, max_length=100)]
Operation = Literal[
    "input",
    "linear",
    "gru",
    "embedding",
    "conv2d",
    "max_pool2d",
    "avg_pool2d",
    "adaptive_avg_pool2d",
    "flatten",
    "reshape",
    "permute",
    "concat",
    "add",
    "matmul",
    "rms_norm",
    "rope",
    "silu",
    "mul",
    "slice",
    "expand",
    "select",
    "relu",
    "gelu",
    "sigmoid",
    "tanh",
    "softmax",
    "log_softmax",
    "scale",
    "layer_norm",
    "batch_norm",
    "dropout",
    "mask",
    "identity",
    "custom",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Block(StrictModel):
    label: Label
    repeat: int = Field(default=1, ge=1)
    state: Identifier | None = Field(
        default=None, description="External input replaced on each iteration."
    )


class Node(StrictModel):
    id: Identifier
    op: Operation
    inputs: list[Identifier] = Field(default_factory=list, max_length=64)
    label: Label | None = None
    block: BlockPath | None = None
    shape: Shape | None = Field(
        default=None, description="Required on input and custom. Otherwise an output assertion."
    )
    params: dict[str, int | float | Annotated[list[int | Identifier], Field(max_length=16)]] = (
        Field(default_factory=dict)
    )
    evidence: str | None = Field(
        default=None, max_length=500, description="Page, section, source lines or assumption."
    )


class Architecture(StrictModel):
    name: Label
    description: str = Field(default="", max_length=500)
    source: str = Field(default="", max_length=500)
    blocks: dict[BlockPath, Block] = Field(default_factory=dict, max_length=256)
    nodes: list[Node] = Field(min_length=1, max_length=512)
