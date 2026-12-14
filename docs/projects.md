# Draw a model directly from your project

Architecture Master reads Python source without importing the project, loading weights or running training code. It can build a diagram directly from a supported PyTorch class. For a model the parser cannot resolve, an agent can use the same source locations to write an editable graph.

## Run the sample

From the Architecture Master checkout, [install the CLI](agents.md#start-in-this-checkout) and activate its environment. The sample contains a [residual classifier](../examples/residual_project/model.py) and a [project configuration](../examples/residual_project/architecture.toml).

```sh
source .venv/bin/activate
archmaster scan examples/residual_project
archmaster project examples/residual_project -o outputs/residual
```

Open `outputs/residual/index.html` in a browser. Select the addition and compare its two incoming shapes. Follow each path back to the tensor where the branch begins. In the source, find the corresponding sum in `ResidualClassifier.forward`. This check catches a common diagram mistake where the skip connection disappears from a list of layers.

## Use your own repository

Keep the Architecture Master environment active and change into the directory containing your model. Both commands default to the current directory.

```sh
cd /path/to/your/model-project
archmaster scan
archmaster project --entry model.py:Net --shape B,3,32,32 -o outputs/model
```

Replace `model.py:Net` with the relative file path and class used by your application. For a file containing a single literal `nn.Sequential`, use just the file path. Check the dimensions **at the model call**. In the example, `B` stands for batch size and the remaining axes describe three channels, 32 rows and 32 columns. A resized or cropped image may have different dimensions from the original file.

The scan lists candidate files and evidence lines. If several classes appear, check where training or inference constructs the model. A helper block's own `forward` method may account for only a fraction of the network.

## Save the entry point

To reuse the selection, add `architecture.toml` at the model project root. With the example values below, the command `archmaster project` reads `model.py` and creates `outputs/model`.

```toml
[model]
entry = "model.py:Net"
input_shape = ["B", 3, 32, 32]
output = "outputs/model"
```

Every build needs a new directory. If you already built the example above, try `archmaster project -o outputs/model-v2`. Open the new bundle or render another view of the same graph.

```sh
archmaster render outputs/model-v2/model.json --style pipeline -o outputs/model-v2/wide.svg
```

| File | What to check |
| --- | --- |
| `index.html` | Select nodes, follow the forward pass and inspect dimensions. |
| `model.json` | Read or revise the graph, including node IDs and ordered inputs. |
| `report.json` | Inspect inferred shapes, uncovered evidence and unchecked operations. |
| `overview.svg` | Compare branches and merges with source code. |
| `pipeline.svg` | Use the horizontal illustration in a presentation or document. |
| `volumes.svg` | Compare spatial resolution and channel depth on eligible CNN chains. |

## Let an agent do the extraction

Connect the [MCP server](../README.md#connect-an-mcp-agent) with `--root` pointing to the model repository. Use `scan_project` with the following arguments.

```json
{"directory":"."}
```

Call `build_project` with a fresh bundle name. If the project already has a configuration, `{"name":"review"}` is enough. An explicit selection looks like this.

```json
{"name":"review","directory":".","entry":"model.py:Net","input_shape":["B",3,32,32]}
```

The server writes the bundle under `outputs/review/` in its configured root. To work on a subproject, set `directory` relative to the root and `entry` relative to that subproject. For example, when the root is the Architecture Master checkout, use `{"name":"sample","directory":"examples/residual_project"}`.

## When direct import stops

The static parser follows a single input through a straight-line `forward(self, x)` with a final tensor return. It handles supported `self.layer(...)` calls, literal `nn.Sequential` attributes, functional ReLU, residual addition, `torch.flatten` and `torch.cat`. It can expand same-file child modules instantiated without arguments. Scan results for other frameworks help you locate definitions for manual review.

For dynamic routing, cross-file modules or other frameworks, inspect the numbered source with `archmaster inspect model.py` or MCP `inspect_source`. Have the agent trace the chosen forward pass, record file and line references in each node’s `evidence` and flag assumptions. Use the [graph reference](graph.md) to encode the operations. Preserve uncertain dimensions as named symbols where supported. The report lists any `custom` operations whose output shapes you supplied manually.

To make that graph the maintained project entry, save it as [a .arch file](language.md) or `mygraph.json` and use this alternative configuration. The graph supplies its own input shapes.

```toml
[model]
entry = "mygraph.json"
output = "outputs/reconstruction"
```

Run `archmaster project` again. Check the graph against source changes before rebuilding, since a JSON or .arch entry reads the saved graph directly.

## Build diagrams on every pull request

Add the following workflow to a Linux GitHub Actions runner in a model repository with an `architecture.toml` file. The action installs Architecture Master in an isolated environment, reads the checked-out model and uploads the HTML, JSON and SVG bundle as a workflow artifact.

```yaml
name: Review model architecture
on: pull_request
permissions:
  contents: read
jobs:
  diagram:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
        with:
          persist-credentials: false
      - uses: Ana7ol/architecture_Master@main
        with:
          directory: .
          artifact: model-review
```

The example tracks the default branch. Pin a reviewed commit for production. Omit the configuration file by adding `entry: model.py:Net` and `shape: B,3,32,32` under `with`. For a monorepo, set `directory` to the model project and give each job a distinct artifact name. The bundle includes model structure and evidence, so match workflow access to the project’s sharing requirements.
