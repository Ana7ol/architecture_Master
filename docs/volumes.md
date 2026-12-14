# Draw a convolutional network as feature maps

Use `--style volumes` to see how spatial resolution, channels and feature counts
change from left to right. The renderer projects each tensor into fresh SVG
geometry. It needs no reference images, model weights or running framework.

```sh
archmaster render examples/resnet.json --style volumes -o outputs/resnet.svg
archmaster render examples/resnet.json --style volumes --focus conv4 -o outputs/stage4.png

archmaster import examples/classifier.py --shape B,3,32,32 -o outputs/classifier.json
archmaster render outputs/classifier.json --style volumes -o outputs/classifier.svg
```

A stack represents `[batch, channels, height, width]`. The front grid shows the
spatial plane. A thicker stack indicates more channels. A slender segmented
column represents `[batch, features]`. The spatial dimensions or feature count
appear above each tensor, and the full shape appears below. Geometry uses
compressed scales and a limited number of slices and cells for readability.
Read exact values from the labels. Symbolic dimensions use representative sizes.

The visible graph must form one chain with one tensor per step. A collapsed
stage can contain branches. For example, `--focus conv4` shows a downsampling
block followed by five residual blocks at the same resolution. To inspect
both paths through the downsampling block, use the standard diagram view.

```sh
archmaster render examples/resnet.json --focus conv4/transition -o outputs/shortcut.svg
```

The Python function accepts a graph dictionary, an `Architecture` or the
result of `analyze`. It returns SVG text. Each tensor group carries
`data-node` and `data-shape` attributes for programmatic inspection.

```python
import json
from pathlib import Path
from architecture_master.volumes import render_volumes

graph = json.loads(Path("examples/resnet.json").read_text())
svg = render_volumes(graph, depth=1)
Path("stages.svg").write_text(svg, encoding="utf-8")
```
