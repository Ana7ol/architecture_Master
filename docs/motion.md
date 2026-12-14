# Animate a neural network

Install the optional Manim Community backend in the same Python environment as Architecture Master. Run these commands from the repository root.

```sh
python -m pip install -e '.[motion]'
archmaster render examples/transformer.json -o outputs/transformer.mp4
archmaster render examples/transformer.json --focus encoder/attention -o outputs/attention.mp4
```

The first movie follows source and shifted target tokens to the prediction. The second follows the query, key and value branches through attention. In the last shot, the eight 64-wide heads become a single 512-wide representation.

## Python API

```python
import json
from pathlib import Path
from architecture_master.motion import render_movie

graph = json.loads(Path("examples/transformer.json").read_text())
render_movie(graph, Path("outputs/cross-attention.mp4"), focus="decoder/cross")
```

`render_movie` accepts a graph dictionary, an `Architecture`, or a validated `Analysis`. Use `depth=0` for blocks, `depth=1` to open one level and `depth=None` to expose all operations. Depth is relative to the selected block. On wide graphs, use `focus` to keep the parallel paths legible.

## Reading the animation

- Pulses trace the graph from left to right. Independent operations at the same stage light up together. Gold marks outputs.
- The footer gives the current operation and its tensor dimensions. A comma separates operands and an arrow points to the result. Repeated signatures appear once.
- Each shot fits up to five stages. Longer paths carry their last stage into the next shot. When a skip connection spans a cut, its originating tensor reappears on the left.
- Numeric labels give the actual dimensions and repeat counts. The cells and stacks are schematic. Their colors do not represent learned weights or measured activations.

Manim draws vector geometry and plain text in a temporary directory, producing a silent 1280 × 720 MP4 at 24 frames per second. It needs no LaTeX installation. The renderer reads the same graph as the static exports and never imports model code or inserts a paper's artwork.
