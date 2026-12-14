# Architecture Master

Turn a model description into editable, shape-checked neural network diagrams. Describe the forward pass once in JSON, then show the whole network, one block, or individual tensor operations. Use Python, the command line, or an MCP agent.

[![Transformer model overview, generated from examples/transformer.json](docs/diagrams/transformer.svg)](docs/diagrams/transformer.svg)

[Expand decoder cross-attention](docs/diagrams/cross-attention.svg) · [See the graph](examples/transformer.json) · [Read the paper notes](examples/README.md)

## Try it locally

Use Python 3.11 or newer. From the repository root, run the following in a POSIX shell.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

archmaster validate examples/transformer.json
archmaster render examples/transformer.json -o outputs/overview.svg
archmaster render examples/transformer.json --depth 1 -o outputs/layers.svg
archmaster render examples/transformer.json --focus decoder/cross -o outputs/attention.png
```

Open the results in a browser. Use `--depth all` for all operations in each block template. Repeated layers carry a multiplier. Use `--focus` to see the inputs crossing into a block. The number of expanded levels is relative to that block.

| Starting point | Workflow | Freshly generated example |
| --- | --- | --- |
| [Transformer paper](https://arxiv.org/abs/1706.03762) | Describe the projections, attention, residuals and repeated layers. | [Full model](docs/diagrams/transformer.svg) · [Cross-attention](docs/diagrams/cross-attention.svg) |
| [ResNet paper](https://arxiv.org/abs/1512.03385) | Trace both sides of each downsampling shortcut. | [ResNet-34](docs/diagrams/resnet.svg) · [Stage 3 transition](docs/diagrams/downsampling.svg) |
| [PyTorch source](examples/classifier.py) | Import a single literal `nn.Sequential` without executing the file. | [Classifier](docs/diagrams/classifier.svg) |
| PDF, diagram image or general code | A multimodal agent reads the evidence, writes a graph and checks the result against the source. | [Source walkthrough](docs/sources.md) |

The two paper examples were authored from the cited papers. Every exported SVG consists of newly drawn shapes, text and paths. Source previews stay separate. The library has no built-in vision model or API key requirement.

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

The `reconstruct` MCP prompt guides the same process. `inspect_source` returns text and optional page or image pixels. `graph_guide` supplies the schema, operation parameters and a sample graph. `import_sequential` parses the supported Python subset. `validate_architecture`, `save_architecture` and `render_architecture` check, persist and draw the graph. To save tokens, pass a saved JSON path to validation or rendering. Render requests can set `preview=false` to skip the PNG response.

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

See the [graph reference](docs/graph.md), [paper reconstructions](examples/README.md), [source formats](docs/sources.md) and [GitHub workflow](CONTRIBUTING.md).
