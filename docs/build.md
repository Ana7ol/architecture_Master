# Build an interactive model in one command

After [installation](../README.md), run any of the examples below from the repository root. Each command creates a new directory. Choose a new name when rebuilding to preserve earlier results.

```sh
archmaster build examples/gallery/deepseek.arch -o outputs/deepseek
archmaster build examples/transformer.json -o outputs/transformer
archmaster build examples/resnet.json -o outputs/resnet
archmaster build examples/classifier.py --shape B,3,32,32 -o outputs/classifier
```

Open the resulting `index.html` in a browser. It works offline and embeds the full model, including its evidence notes. Review those notes before sharing it.

| File | What to use it for |
| --- | --- |
| `index.html` | Explore nested blocks, select tensors and replay the flow. |
| `model.json` | Edit the graph and rebuild, or render one branch separately. |
| `pipeline.svg` | Trace branches and merge points in a horizontal illustration. |
| `overview.svg` | Insert a vector overview in documentation or a paper. |
| `report.json` | Check all inferred shapes, exits, unchecked operations and source notes. |
| `volumes.svg` | See a linear sequence of feature maps or vectors. Included when the collapsed graph is a single chain of rank-2 or rank-4 tensors with one output per stage. |

## Check a reconstruction

In the Transformer viewer, open the decoder and then cross-attention. Select the score operation. Its dimensions are `B × 8 × T × S`, so changing target length affects the rows and changing source length affects the columns. For a separate figure from the saved model, run this command.

```sh
archmaster render outputs/transformer/model.json --focus decoder/cross -o outputs/cross.svg
```

The ResNet overview can show feature volumes because each stage hides its internal forks. To inspect the two paths that must have matching shapes for addition, open the first downsampling block in stage 3.

For a new PDF, image or general source file, [inspect it with an agent](sources.md) and have the agent write a graph first. Direct Python input supports one literal `torch.nn.Sequential` and requires an input shape. The importer parses the constructor without executing the program.

## Agent and Python use

For an MCP agent, call `build_model` with a graph object or a path relative to the configured root. Set `name` to a new folder name under `outputs/`. For a supported Python source, supply `input_shape` as a list.

```json
{"graph": "examples/classifier.py", "name": "classifier-review", "input_shape": ["B", 3, 32, 32]}
```

In Python, provide an output directory directly.

```python
from architecture_master import build_model

summary = build_model("examples/classifier.py", "outputs/classifier-v2",
                      input_shape=["B", 3, 32, 32])
assert summary["outputs"] == {"linear_6": ["B", 10]}
assert summary["unchecked"] == []
```

The summary counts nodes with evidence notes, including assumptions. The report lists each note and every node missing a note. These counts measure annotation coverage. Verify the claims against the source, particularly declared shapes in `unchecked`, skipped connections and repeated blocks.
