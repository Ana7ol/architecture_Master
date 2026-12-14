# Use Architecture Master with an agent

The [skill](../skills/architecture-master/SKILL.md) guides an agent from your repository to an interactive model. The agent finds the entry point, checks the input shape, extracts supported PyTorch operations and compares the diagram with the actual forward pass. It can also reconstruct a model from other source code, papers and images.

## Start in your model project

Open the repository containing your model. Set the MCP server’s `--root` to that directory, keeping the executable in Architecture Master’s virtual environment. For CLI-only access, give the agent the paths to the skill and the installed `archmaster` executable. Neither approach requires installing the renderer in the training environment.

To make the skill discoverable in a separate Codex project, run this once from your model repository after replacing the example path with the location of your Architecture Master checkout. Skip the link if the skill already exists.

```sh
tool=/absolute/path/to/Architecture_Master
mkdir -p .agents/skills
ln -s "$tool/skills/architecture-master" .agents/skills/architecture-master
"$tool/.venv/bin/archmaster" scan
```

Try this request, or follow the [project walkthrough](projects.md) for a runnable example.

> Use $architecture-master to diagram the model our inference script instantiates. Find the input shape from preprocessing and the model call. Build an interactive view with the residual paths intact and export a horizontal SVG. Cite the source lines behind any uncertain dimensions. Leave the training code unchanged.

## Start in this checkout

Use Python 3.11 or newer. From the repository root in a POSIX shell, install the package in a local virtual environment if needed.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

Ask your agent to read the skill by path. This works without registering an MCP server.

> Read skills/architecture-master/SKILL.md and use .venv/bin/archmaster to build an interactive model from examples/transformer.json. Expand decoder/cross and export it as SVG. Show why the score matrix has shape [B, 8, T, S].

For [Codex project discovery](https://developers.openai.com/codex/skills/), link the skill inside this checkout once. Skip this step if the project already has a skill with that name.

```sh
mkdir -p .agents/skills
ln -s ../../skills/architecture-master .agents/skills/architecture-master
```

You can now invoke `$architecture-master`. For another skill-capable agent, point its project skill loader at the `skills/architecture-master` folder. For a tool-only client, connect the [stdio MCP server](../README.md#connect-an-mcp-agent) and use its `reconstruct` prompt.

## Try a real task

**Extract a class from a repository**

> Use $architecture-master to scan examples/residual_project. Check the entry point and shape in architecture.toml against model.py. Build a new bundle, then identify the tensors entering the residual sum and explain why their shapes agree.

**Read a paper and an existing diagram**

> Use $architecture-master on inputs/paper.pdf and inputs/model.png. Compare the shortcut in the diagram with the equations. Record which details come from each source. Build an interactive model, then export an overview and a close-up of the shortcut. Flag uncertain channel counts.

**Start from Python**

> Use $architecture-master on examples/classifier.py with input [B, 3, 32, 32]. Draw the feature maps, then explain the exact input width of the final linear layer.

**Check an edit**

> Use $architecture-master to examine examples/resnet.json. On a copy, change the projection stride in conv3/transition from 2 to 1. Identify the first incompatible merge and show both input shapes. Keep the original unchanged.

## Reproduce the results

```sh
.venv/bin/archmaster build examples/transformer.json -o outputs/translation
.venv/bin/archmaster render outputs/translation/model.json --focus decoder/cross -o outputs/cross.svg
.venv/bin/archmaster build examples/classifier.py --shape B,3,32,32 -o outputs/vision
```

To build the same two bundles over MCP, call `build_model` once per input with the arguments below. Choose new names if you already ran the CLI commands.

```json
{"graph":"examples/transformer.json","name":"translation"}
```

```json
{"graph":"examples/classifier.py","input_shape":["B",3,32,32],"name":"vision"}
```

Open `outputs/translation/index.html` locally. Set S to 13 and T to 17, open the decoder's cross-attention and select the scores. Each head should produce a 17 × 13 matrix. Play the forward pass and export the focused SVG.

Each bundle includes `model.json` for edits, `overview.svg` and `pipeline.svg` for figures, and `report.json` for checks. Compatible CNN chains also get `volumes.svg`. The classifier's last spatial map has 16 channels at 4 × 4, so the final linear layer takes 256 features per example.

The interactive file contains the graph and its evidence, including blocks outside the initial view. Check these fields before sharing. For a paper or screenshot, [inspect individual pages](sources.md) and have the agent write a graph before calling `build_model`.
