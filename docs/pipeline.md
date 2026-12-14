# Trace a model from left to right

Choose `--style pipeline` for a dark horizontal SVG or PNG. This view keeps
branches, skip connections and merge points visible. Each arrow inherits the
color of its source. Mint marks incoming tensors, periwinkle marks operations
and peach marks the outputs of the selected view.

```sh
archmaster render examples/transformer.json --style pipeline -o outputs/overview.svg
archmaster render examples/transformer.json --style pipeline --focus decoder -o outputs/decoder.svg
archmaster render examples/resnet.json --style pipeline --focus conv3/transition -o outputs/shortcut.png
```

Follow the two arrows entering the decoder. The encoder supplies source memory
and the target embedding supplies the initial decoder state. Focusing on the
decoder exposes each residual path. Focusing on the ResNet transition shows
how both branches reach the same shape before addition.

For large models start with the overview and focus on one block at a time.
The label under each illustration gives its inferred output shape. The
illustrations use schematic cells, curves and stacks. They represent structure
and do not encode measured activations or weights.

```python
import json
from pathlib import Path
from architecture_master.pipeline import render_pipeline

graph = json.loads(Path("examples/transformer.json").read_text())
svg = render_pipeline(graph, focus="decoder/cross")
Path("attention.svg").write_text(svg, encoding="utf-8")
```
