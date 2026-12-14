# Four reproducible model reviews

Use the [local installation](../README.md) to run these examples from the repository root, or extract the demo ZIP from GitHub Actions and open each model’s `index.html`. The archive contains editable models, validation reports and original vector diagrams. It requires no server, training data or model weights.

## 1. Review an attention implementation

A reviewer needs to distinguish decoder cross-attention from self-attention in [the Transformer](https://arxiv.org/abs/1706.03762). Inspect the score matrix before looking at the final output.

```sh
archmaster build examples/transformer.json -o outputs/translation
archmaster render outputs/translation/model.json --focus decoder/cross -o outputs/translation/cross-attention.svg
```

Open the decoder, then cross-attention. Trace the queries from the decoder and both keys and values from the encoder. With 17 target tokens and 13 source tokens, every head should have 17 query rows and 13 key columns. The `cross_scores` entry in `report.json` must read `["B", 8, "T", "S"]`. The weighted values have shape `["B", 8, "T", 64]`.

[View the generated cross-attention diagram](diagrams/cross-attention.svg)

## 2. Debug a residual shortcut

During a [ResNet-34](https://arxiv.org/abs/1512.03385) refactor, the first block in stage 3 changes the image resolution and doubles the channel count. Reviewers need to see the compressed stage progression and both branches of the residual sum.

```sh
archmaster build examples/resnet.json -o outputs/vision
archmaster render outputs/vision/model.json --focus conv3/transition -o outputs/vision/shortcut.svg
```

In `volumes.svg`, find the transition from 64 channels at 56 × 56 to 128 channels at 28 × 28. In `shortcut.svg`, check the stride of the 1 × 1 projection. Both branches must reach `["B", 128, 28, 28]`. To reproduce a common bug, change `conv3_down_proj.params.stride` to 1 in a copy of the graph and run `archmaster validate` on that copy. The `conv3_down_add` operation will report a mismatch.

[Compare the feature maps](diagrams/resnet-volumes.svg) · [Inspect the shortcut](diagrams/downsampling.svg)

## 3. Check a classifier before training

A teammate changed the image encoder. Check the expected input width of the final linear layer without importing PyTorch or running the submitted Python file.

```sh
archmaster build examples/classifier.py --shape B,3,32,32 -o outputs/classification
archmaster validate outputs/classification/model.json
```

The [example classifier](../examples/classifier.py) pools to 16 channels at 4 × 4, so the flattened width is 256. The final output has 10 scores per image. Compare the evidence line numbers in `report.json` with the source. The [static importer](sources.md) follows one literal sequential chain and omits the surrounding program.

## 4. Review a model in a pull request

Run `archmaster project examples/residual_project -o outputs/review`. The [Python forward pass](../examples/residual_project/model.py) adds the stem output back to the transformed features. Both tensors must be 32 channels at 32 × 32. The report traces their sum to line 31. Use the [GitHub Action](projects.md#build-diagrams-on-every-pull-request) to rebuild the bundle for each proposed model change.

## 5. Review a small and a large model

Follow the [MNIST regression experiment](mnist.md) and the [DeepSeek-V3 reconstruction](deepseek.md). The offline ZIP includes the grouped MNIST model and the DeepSeek model with both editable `.arch` sources. The public gallery uses the raw static import for MNIST.

## Reproduce the CI artifact

```sh
python -I scripts/release_demos.py outputs/architecture-master-demos.zip
```

Choose a new ZIP filename on each run. The script runs the installed CLI, validates all six saved models, checks the dimensions above and parses each exported SVG. Only the public examples enter the archive.

For pull requests and pushes to `main`, `feature/**` and `fix/**`, open the **Checks** run in GitHub Actions and download **packages-and-demos**. The archive includes a wheel built from the source distribution and the demo ZIP generated with that installed wheel. The **transformer-motion** artifact contains a Manim animation of the forward pass. A separate Linux job exercises the browser viewer in Chromium and decodes a rendered MP4. For review, compare the affected diagrams with the cited [paper sections and modeling assumptions](../examples/README.md).

A pushed `v*` tag also runs the checks. The tag must match the installed package version with a leading `v`. After the tests and packaging checks pass, the release job attaches those same three files to a GitHub Release. It uses the repository token and requires no package registry credentials.
