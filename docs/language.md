# Author a diagram in .arch

A short text file describes the model once. The compiler checks the tensors and builds the same graph as the [JSON format](graph.md). Use the CLI or MCP to choose which blocks to expand. The syntax uses a restricted set of Python declarations. Architecture Master parses the text without importing or executing it.

Try this in `residual.arch`.

```python
model("Residual network", source="Design sketch")
x = input([B, 64], label="Features")
with block("layer", "Residual layer", repeat=3, evidence="Design assumption"):
    h = linear(x, out_features=64)
    y = add(x, h, expect=[B, 64])
```

```sh
archmaster validate residual.arch
archmaster build residual.arch -o outputs/residual
archmaster render residual.arch --focus layer --style pipeline -o outputs/layer.svg
archmaster compile residual.arch -o outputs/editable.json
```

Try changing `out_features` to 32. The compiler points to the addition where the branches stop matching. Fix the projection or change the shortcut deliberately.

## Writing rules

- Start with `model("Title")`. Optional `source` and `description` record provenance and scope.
- Bind each tensor once and use it only after declaration. Terminal tensors are outputs. Use a short identifier starting with a letter. In a dimension list, `B` and `T` are symbols. Reusing the same symbol asserts equal lengths.
- Pass input tensors in order and [operation parameters](graph.md#supported-operations) by keyword. Use `expect=[B,T,64]` to check a calculated result. Use `reshape(x, shape=[B,T,64])` to specify a new layout. Flattening requires concrete sizes on merged axes.
- Set `label` for display and `evidence` for a source location or assumption. An operation inherits its enclosing block’s evidence unless it supplies its own.
- Use `custom(x, label="Expert IDs", shape=[B,T,8])` to declare an unsupported operation. The report lists it under `unchecked`. Validation trusts that shape downstream.
- Nest `with block("id", "Label")` declarations to create paths like `sparse/moe/router`. A `repeat` above one needs one exit matching the first external input. Specify `state="name"` to choose another incoming tensor. This checks one iteration's interface. It makes no claim about shared weights.
- After `model`, optionally define single-input templates. Each call creates a block named after the assigned tensor. Internal tensors get the call name as a prefix. A template can contain nested blocks and primitive operations. It must return one local tensor. Calls between templates, loops, imports, attributes, and arbitrary expressions are rejected.
- Use UTF-8. Limit each file to 256 KiB and the expanded graph to 512 nodes and 256 blocks. Use comments beginning with `#`.

```python
model("Two projections")
def project(x):
    h = linear(x, out_features=64)
    a = silu(h)
    return a

x = input([B, 32])
first = project(x, label="Stem")
second = project(first, label="Head")
```

## From an agent

Use `graph_guide` to discover the syntax. Call `compile_architecture` with inline `source` to receive JSON. Include a plain `filename` to store the text once and receive a report and a path. Pass that path to `build_model`, `validate_architecture` or `render_architecture`. Existing files stay intact.

```json
{"source":"model(\"Example\")\nx = input([B, 64])\ny = linear(x, out_features=10)","filename":"example.arch"}
```

```json
{"graph":"outputs/example.arch","name":"example-review"}
```

The Python API exports `compile_arch(text)`, `load_graph(path)` and `build_model(path, output)`. For a maintained project diagram, set `entry = "model.arch"` under `[model]` in `architecture.toml`. Check it against the upstream source after each change. See [MNIST](mnist.md) and [DeepSeek-V3](deepseek.md) for two different workflows.
