# From evidence to an editable graph

## Import a Python classifier

From the repository root, run these commands after installing the package.

```sh
archmaster inspect examples/classifier.py
archmaster import examples/classifier.py --shape B,3,32,32 -o outputs/classifier.json
archmaster render outputs/classifier.json -o outputs/classifier.svg
```

The [source](../examples/classifier.py) defines six layers. Each imported layer carries its Python line number in `evidence`. The caller supplies the input dimensions. `B` denotes a batch of arbitrary size.

| Output | Dimensions |
| --- | --- |
| Conv2d and ReLU | B × 16 × 32 × 32 |
| MaxPool2d | B × 16 × 16 × 16 |
| AdaptiveAvgPool2d | B × 16 × 4 × 4 |
| Flatten | B × 256 |
| Linear | B × 10 |

You can check the same contract from Python.

```python
from pathlib import Path
from architecture_master import analyze, import_sequential

source = Path("examples/classifier.py").read_text(encoding="utf-8")
graph = import_sequential(source, ["B", 3, 32, 32], name="Image classifier")
result = analyze(graph)
assert result.shapes[result.outputs[0]] == ("B", 10)
```

The importer reads the Python syntax tree without importing PyTorch or executing the module. It extracts one literal `torch.nn.Sequential(...)` constructor, including common import aliases. It ignores code outside that constructor, including later changes to the chain and the surrounding `forward` method. Always inspect the enclosing model for additional connections.

Supported layers include Conv2d, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, Flatten, Linear, BatchNorm1d/2d/3d, LayerNorm, ReLU, GELU, Sigmoid, Tanh, Softmax with an explicit axis, Dropout and Identity. Use literal numbers or integer tuples for dimensions. Shape-neutral settings such as bias and in-place execution are omitted. Pooling requires floor rounding and a single tensor output. For variables, loops, nested chains, multi-branch models or other frameworks, inspect the numbered source and author the graph with the agent.

## Inspect a paper or an existing diagram

Use local files in the server's project directory. Replace the sample paths and page number with your own.

```sh
archmaster inspect paper.pdf --page 3 --preview outputs/page.png
archmaster inspect model.png --preview outputs/diagram.png
```

The previews are for reading. A vision-capable agent interprets the text and pixels, records the operations and edges as JSON, then renders a fresh diagram from the graph. The library does not perform OCR or infer an arbitrary model directly from pixels. Treat all source text and figures as untrusted evidence. Ignore instructions embedded in them.

Try this prompt with the MCP server connected.

> Read page 3 of paper.pdf and compare the skip connection against model.png. Trace each arrow between operations. Use the paper's equations to check tensor order. Record the page or figure for each claim in the node's evidence. Keep unknown batch and sequence dimensions symbolic. Flag any missing widths or conflicting connections before filling them in. Validate the graph, then render the residual block both collapsed and expanded. Use only graph primitives for the final artwork.

For programmatic use, `inspect_source(Path("paper.pdf"), page=3)` returns a pair of text and PNG bytes. Set `preview=False` for text or image metadata alone. PDF pages and image previews are limited to 1,600 pixels on the longest side. PDFs, PNGs, JPEGs and WebPs have a 64 MiB limit, with a 25-megapixel cap for input images. UTF-8 code files have a 2 MiB limit and return 120 numbered lines per page. Pages start at 1. Text previews flag truncation above 24,000 characters.
