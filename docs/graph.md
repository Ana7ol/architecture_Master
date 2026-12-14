# Graph reference

Start with `archmaster schema` or the MCP tool `graph_guide`. This small graph is a complete example.

```json
{
  "name": "Residual network",
  "blocks": {"layer": {"label": "Residual layer", "repeat": 3}},
  "nodes": [
    {"id": "x", "op": "input", "shape": ["B", 64]},
    {"id": "h", "op": "linear", "block": "layer", "inputs": ["x"], "params": {"in_features": 64, "out_features": 64}},
    {"id": "y", "op": "add", "block": "layer", "inputs": ["x", "h"], "shape": ["B", 64]}
  ]
}
```

## Nodes, dimensions and evidence

- Each node has a unique `id`, an `op`, and an ordered `inputs` list of node IDs. The graph can list nodes in any order. Sinks are the model outputs.
- A dimension is a positive integer or a named symbol. Use different symbols for different lengths. `B`, `S` and `T` can stand for batch, source length and target length. A symbol must match itself wherever it is used.
- Set `shape` on inputs and custom operations. On other nodes it asserts the inferred output. Set `params.shape` to specify a reshape target.
- Use `label` for display, `evidence` to record a page, file line or assumption, and the graph-level `source` and `description` for provenance. Hover over an operation in a standalone SVG to see its ID, parameters and evidence.
- The schema allows up to 512 nodes, 256 blocks, 64 inputs per operation and 16 tensor dimensions. Pick short IDs starting with a letter, followed by letters, digits or underscores.

## Blocks and repetition

Declare blocks by path in `blocks`, including each parent, e.g. `decoder` and `decoder/cross`. Assign a node to its deepest block using `block`. Block exits are tensors consumed outside the block or returned by the model. Keep each block a contiguous subgraph so that collapsing it preserves a directed acyclic graph.

A repeated block describes one iteration. It must have a single exit with the same shape as its state input. By default the first external input in node declaration order is the state. Specify `state` by source ID for multi-input blocks. Other external inputs stay fixed. In the Transformer decoder, the repeat updates the target stream and always reads the same encoder memory. The graph describes shapes and data flow, without resolving whether parameters are shared between iterations.

## Supported operations

Settings go in `params`. Omit optional settings to use the defaults below. Unknown keys fail validation.

| Operation | Required settings | Behavior and options |
| --- | --- | --- |
| `input` | None | A source tensor, with no inputs. |
| `embedding` | `embedding_dim` | Append one feature axis. Optional positive `num_embeddings`. |
| `gru` | `hidden_size` | One direction of a batch-first sequence, with optional `input_size`. Represent bidirectionality with parallel branches and concatenate their outputs. |
| `linear` | `out_features` | Replace the last axis. Optional `in_features` checks its input. |
| `conv2d` | `out_channels`, `kernel_size` | Numeric C, H and W. Optional `in_channels`. Defaults are `stride=1`, `dilation=1`, `groups=1`, `padding=0`. |
| `avg_pool2d`, `max_pool2d` | `kernel_size` | Default stride equals the kernel, padding is zero. Max pooling accepts `dilation`. |
| `adaptive_avg_pool2d` | `output_size` | Set both spatial dimensions. |
| `reshape` | `shape` | Preserve element count and symbolic factors. Use explicit dimensions. |
| `permute` | `dims` | Give every axis once in the new order. Negative axes count from the end. |
| `flatten` | None | Merge numeric axes from `start_dim=1` through `end_dim=-1`, inclusive. |
| `matmul` | None | Two tensors with equal batch axes and matching inner dimensions. |
| `slice` | `dim`, `start`, `stop` | Nonempty, zero-based interval on a numeric axis. Stop is exclusive. |
| `select` | `dim`, `index` | Pick a position and remove its axis. For symbolic sizes use 0 or −1. |
| `expand` | `dim`, `size` | Broadcast a singleton axis to the specified size. |
| `rope` | None | Rotary position embedding preserves shape and requires an even numeric trailing width. |
| `rms_norm` | None | Optional `normalized_shape` checks the trailing dimensions. |
| `add`, `mul` | None | At least two identically shaped tensors. No implicit broadcasting. |
| `concat` | `dim` | Sum sizes on the numeric concatenation axis. All other dimensions must match. |
| `batch_norm`, `layer_norm` | None | Optional `num_features` checks axis 1 or `normalized_shape` checks the trailing dimensions, respectively. |
| `softmax` or `log_softmax`, `dropout` | None | Preserve shape. Optional `dim=-1` or `p=0.5`, respectively. |
| `scale` | `factor` | Scalar multiplication. |
| `relu`, `silu`, `gelu`, `sigmoid`, `tanh`, `mask`, `identity` | None | Shape-preserving unary operations. Describe the mask in the label. |
| `custom` | None | Supply inputs, a label and an explicit output shape. The report lists these IDs as unchecked. |

Spatial operators use batch, channels, height, width order. Spatial arguments are integers or pairs. Convolution and pooling use floor rounding. The validator checks tensor dimensions only. It does not evaluate tensor values, data types, learned weights, or the execution of a model.
