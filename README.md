# Architecture Master

[![Checks](https://github.com/Ana7ol/architecture_Master/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/Ana7ol/architecture_Master/actions/workflows/checks.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-126858)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-38649b)](pyproject.toml)

**Trace a PyTorch model into an interactive diagram. Check tensor shapes and follow each operation back to its source.**

[Explore 10 models](https://ana7ol.github.io/architecture_Master/) · [Watch the 30-second demo](https://ana7ol.github.io/architecture_Master/assets/launch.mp4) · [Write a diagram in .arch](docs/language.md)

[![An original illustration of both streams of the Transformer forward pass](docs/diagrams/transformer-pipeline.svg)](docs/diagrams/transformer-pipeline.svg)

[Project integration](docs/projects.md) · [Agent skill](docs/agents.md) · [MCP setup](#connect-an-mcp-agent) · [Worked examples](docs/use-cases.md) · [GitHub Action](docs/projects.md#build-diagrams-on-every-pull-request)

## Why keep a diagram in your project?

Change the second convolution in PyTorch’s MNIST example from 3 × 3 to 5 × 5. The first linear layer still expects 9,216 inputs, but pooling now leaves 7,744. The [reproducible check](docs/mnist.md#break-the-model-on-purpose) catches the mismatch at line 28 without running the model. The same check can run on a pull request.

| Try it | How the diagram was made |
| --- | --- |
| [MNIST](https://ana7ol.github.io/architecture_Master/mnist/) | [Trace the actual PyTorch code](docs/mnist.md) and compare all 13 operations with a [grouped text version](examples/gallery/mnist.arch). |
| [DeepSeek-V3](https://ana7ol.github.io/architecture_Master/deepseek/) | [Read the inference code](docs/deepseek.md) and describe the 61-layer decoder in `.arch`. Three custom routing shapes are declared. |
| [ViT, U-Net and BERT](docs/gallery-vision.md) | Reconstruct the patch projection, skip paths and encoder from the papers. |
| [GCN, sparse MoE and Mamba](docs/gallery-sequence.md) | Explore graph propagation, routing and state-space layers. |

## Try a project

Use Python 3.11 or newer. From the repository root in a POSIX shell, run these commands.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
archmaster scan examples/residual_project
archmaster project examples/residual_project -o outputs/review
```

Open **`outputs/review/index.html`**. Select the addition and follow its two input paths back to the [model code](examples/residual_project/model.py). A plain list of layers would lose this skip connection. The importer follows the forward pass without executing the Python file.

For your own project, run `archmaster scan` from its root and select a model with `archmaster project --entry model.py:Net --shape B,3,32,32`. To repeat the selection, save [three settings](examples/residual_project/architecture.toml) in `architecture.toml`. In an agent session, try this request.

> Use Architecture Master to find the image classifier in this project. Trace its forward pass, show where branches merge, and check the tensor dimensions. Give me an interactive model and an illustrated pipeline for the README. Cite the source lines and flag anything you had to infer.

## Draw a model from text

Save this as `residual.arch`. The [language](docs/language.md) also supports nested blocks, reusable templates, assertions and source notes. The parser reads declarations without running Python.

```python
model("Residual network")
x = input([B, 64])
with block("layer", "Residual layer", repeat=3):
    h = linear(x, out_features=64)
    y = add(x, h, expect=[B, 64])
```

```sh
archmaster build residual.arch -o outputs/residual
archmaster render examples/gallery/deepseek.arch --focus sparse/moe --style pipeline -o outputs/moe.svg
```

[![DeepSeek-V3 with three dense and 58 MoE layers](docs/diagrams/deepseek.svg)](https://ana7ol.github.io/architecture_Master/deepseek/)

## Explore the dimensions

```sh
archmaster build examples/transformer.json -o outputs/translation
archmaster render examples/transformer.json --focus decoder/cross -o outputs/attention.svg
archmaster build examples/resnet.json -o outputs/vision
```

In the translation viewer, open the decoder and then cross-attention. Set B to 3, S to 13 and T to 17. Each of the eight heads compares 17 queries against 13 keys. The inspector shows 5,304 score elements across the batch. Its FP16 estimate refers to this tensor alone. Export SVG keeps the displayed dimensions. Reset returns to the symbolic view.

![Interactive cross-attention with source, target and batch sizes](docs/explorer.png)

## Choose a view

Every [build](docs/build.md) produces an offline HTML viewer, editable `model.json`, evidence and shape report, vertical overview and illustrated horizontal pipeline. Compatible CNNs also get a feature-map diagram. All figures use fresh vector geometry.

[![Spatial resolution and channel depth of ResNet-34](docs/diagrams/resnet-volumes.svg)](docs/diagrams/resnet-volumes.svg)

Use [pipeline](docs/pipeline.md) for slide illustrations and [volumes](docs/volumes.md) for convolutional shapes. The optional [Manim backend](docs/motion.md) animates the forward pass.

```sh
archmaster render examples/transformer.json --style pipeline --focus decoder -o outputs/decoder.svg
archmaster render examples/resnet.json --style volumes -o outputs/maps.png
python -m pip install -e '.[motion]'
archmaster render examples/transformer.json -o outputs/transformer.mp4
```

Set `--depth 1` to expand one level or `--depth all` for operations. `--focus` selects a block and retains its incoming tensors. A multiplier marks repeated layers.

| Starting point | Workflow | Freshly generated example |
| --- | --- | --- |
| [Transformer paper](https://arxiv.org/abs/1706.03762) | Describe the projections, attention, residuals and repeated layers. | [Full model](docs/diagrams/transformer.svg) · [Cross-attention](docs/diagrams/cross-attention.svg) |
| [ResNet paper](https://arxiv.org/abs/1512.03385) | Trace both sides of each downsampling shortcut. | [ResNet-34](docs/diagrams/resnet.svg) · [Stage 3 transition](docs/diagrams/downsampling.svg) |
| [PyTorch source](examples/classifier.py) | Import a single literal `nn.Sequential` without executing the file. | [Classifier](docs/diagrams/classifier.svg) |
| PDF, diagram image or general code | A multimodal agent reads the evidence, writes a graph and checks the result against the source. | [Source walkthrough](docs/sources.md) |

The Transformer and ResNet examples were authored from the cited papers. Every exported SVG consists of newly drawn shapes, text and paths. Source previews stay separate. The library has no built-in vision model or API key requirement.

## Connect an MCP agent

The package installs a local stdio server. In Codex, run this once from the project root after installation.

```sh
codex mcp add architecture-master -- "$PWD/.venv/bin/archmaster-mcp" --root "$PWD"
```

For another client, configure its MCP command with absolute paths and the same arguments.

```json
{
  "mcpServers": {
    "architecture-master": {
      "command": "/absolute/project/.venv/bin/archmaster-mcp",
      "args": ["--root", "/absolute/project"]
    }
  }
}
```

Choose a root containing only material you want the agent to read. The server reads supported local files within that directory, skips hidden paths and writes new files under `outputs/`. Use the ignored `inputs/` directory for local PDFs or images. Your host agent determines which source content reaches its model.

Try asking the agent this.

> Inspect inputs/model.pdf, especially the architecture diagram and the paragraphs describing tensor sizes. Build an editable graph with evidence for each uncertain edge. Validate the shapes. Save model.json and draw overview.svg, then expand the attention block in attention.svg. Compare the generated arrows with the paper and tell me what you had to assume.

The `reconstruct` MCP prompt guides the same process. For repositories, start with `scan_project` and `build_project`. For a graph or a single Python chain, `build_model` creates the full bundle. `inspect_source` returns text and optional page or image pixels. `graph_guide` supplies the schema, operation parameters and a sample graph. `import_sequential` parses the supported Python subset. `validate_architecture`, `save_architecture` and `render_architecture` check, persist and draw the graph. `compile_architecture` accepts inline `.arch` text and optionally saves it under `outputs/`. To save tokens, pass a saved JSON or `.arch` path to validation or rendering. Render requests can set `preview=false` to skip the PNG response.

## Python API

```python
import json
from pathlib import Path
from architecture_master import analyze, render

graph = json.loads(Path("examples/transformer.json").read_text())
model = analyze(graph)
assert model.shapes["cross_scores"] == ("B", 8, "T", "S")
render(model, "outputs/cross.svg", focus="decoder/cross")
```

For a code-only example, run these two commands.

```sh
archmaster import examples/classifier.py --shape B,3,32,32 -o outputs/classifier.json
archmaster render outputs/classifier.json -o outputs/classifier.svg
```

## What validation establishes

A graph must be acyclic with known inputs and valid operator arguments. The checker infers dimensions, tests optional output assertions, and rejects incompatible residuals, matrix products, reshapes and repeated states. It flags `custom` outputs as unchecked. A shape-compatible graph can still misinterpret a paper or omit a connection. Check the source, particularly ambiguous labels, masking semantics and weight sharing.

Automatic extraction currently covers a static, single-input subset of PyTorch. For dynamic routing, cross-file modules and other frameworks, the agent traces the source and authors the graph. Use a vision-capable agent for images and scanned pages.

See the [graph reference](docs/graph.md), [paper reconstructions](examples/README.md), [source formats](docs/sources.md) and [GitHub workflow](CONTRIBUTING.md).

## License

[MIT](LICENSE). The PyTorch source excerpt in the demo is covered by the [PyTorch examples license](docs/pytorch-license.txt).
