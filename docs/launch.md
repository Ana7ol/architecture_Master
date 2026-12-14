# Share Architecture Master

[Interactive gallery](https://ana7ol.github.io/architecture_Master/) ·
[Repository](https://github.com/Ana7ol/architecture_Master) ·
[MNIST walkthrough](mnist.md) · [30-second demo](assets/launch.mp4)

![Architecture Master shows 64 feature maps of 12 by 12 cells flattening into 9,216 features per MNIST image at line 27 of main.py.](assets/social.png)

The [preview generator](../scripts/social_preview.py) reads the [traced MNIST graph](../examples/gallery/mnist.json).
The dimensions and line number come from the graph. Tile colors illustrate the arrangement of cells.
Regenerate the 1280 × 640 PNG after installation with `python scripts/social_preview.py`.

## Before sharing

- [ ] Open the public gallery signed out, check all ten examples and try **Flatten** in [MNIST](https://ana7ol.github.io/architecture_Master/mnist/).
- [ ] Confirm the public repository includes the MIT license, the DeepSeek-V3 `.arch` example and the [trace reproduction steps](mnist.md).
- [ ] Upload [social.png](assets/social.png) as the repository preview and check the link card on a phone. For image posts, use the alt text “Architecture Master shows 64 feature maps of 12 by 12 cells flattening into 9,216 features per MNIST image.”
- [ ] Review each community's project-sharing rules and adapt the draft. Disclose authorship and ask one concrete question.

## Show HN

**Title** — Show HN: Architecture Master – Interactive neural network diagrams from PyTorch code

**Link** — [Try the gallery](https://ana7ol.github.io/architecture_Master/)

**First comment**

I built Architecture Master to answer questions like “Where did the 9,216 inputs to this linear layer come from?”

Open MNIST and click Flatten. The input has 64 channels of 12 × 12 cells each. You can trace the operation to line 27 of the model. I supplied the input shape, and the static importer followed the Python source without running the training script.

The importer handles a subset of PyTorch. For more complex models, you can write a graph in `.arch` and check its tensor shapes. The DeepSeek-V3 example is hand-authored from source. Custom operations expose the shapes we had to supply.

[Source and setup](https://github.com/Ana7ol/architecture_Master). Which operation would you try to trace first?

## Reddit

**Title** — [P] I built a model diagram tool that shows where each tensor shape comes from

The `9,216` in the PyTorch MNIST classifier makes sense once you can see the preceding layers. Two unpadded convolutions take the image from 28 × 28 to 24 × 24. Pooling brings it to 12 × 12. Flatten keeps all 64 channels, so the first linear layer receives 9,216 features.

I used Architecture Master to extract that 13-node graph from `forward` with a supplied input shape. The [interactive demo](https://ana7ol.github.io/architecture_Master/mnist/) lets you inspect the source lines. The importer supports a subset of PyTorch. The paper examples are editable reconstructions with evidence notes.

[Code and reproduction steps](https://github.com/Ana7ol/architecture_Master). When you review a model, which tensor dimensions do you wish were visible by default?

## LinkedIn

Why does a classifier for 28 × 28 images need a linear layer with 9,216 inputs?

I built Architecture Master so an agent can turn a model into a diagram you can inspect. In the PyTorch MNIST example, click Flatten to see 64 feature maps of 12 × 12 cells become a single vector. Then follow the operation back to the Python source.

The MIT-licensed project includes a Python API, a CLI and an MCP server for coding agents. You can also author a graph in `.arch`, check shapes and export a diagram for a README or model review.

[Explore ten interactive examples](https://ana7ol.github.io/architecture_Master/) · [Get the code](https://github.com/Ana7ol/architecture_Master)

## X

I built Architecture Master to trace model diagrams back to code.

Why 9,216 features in PyTorch's MNIST classifier? Click Flatten. You’ll see 64 × 12 × 12 and the source line behind it.

Try it at <https://ana7ol.github.io/architecture_Master/mnist/>
