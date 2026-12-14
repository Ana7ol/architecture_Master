# Trace a real PyTorch classifier

[Open the MNIST demo](https://ana7ol.github.io/architecture_Master/mnist/) ·
[View the traced graph](../examples/gallery/mnist.json) ·
[Inspect the original model](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py#L10-L33)

I scanned the PyTorch examples repository with only `mnist/` checked out.
Architecture Master found `Net` on line 10. I supplied the input shape for
a batch of 28 × 28 grayscale images. The tracer followed `forward` without
importing PyTorch, downloading the dataset or executing the training script.

## Reproduce the trace

After [installation](../README.md), run from this repository's root. Use a
fresh output directory for each build.

```sh
git clone --filter=blob:none --sparse https://github.com/pytorch/examples.git tmp/pytorch-examples
git -C tmp/pytorch-examples checkout --detach acc295dc7b90714f1bf47f06004fc19a7fe235c4
git -C tmp/pytorch-examples sparse-checkout set mnist
archmaster scan tmp/pytorch-examples
archmaster project tmp/pytorch-examples --entry mnist/main.py:Net --shape B,1,28,28 -o outputs/mnist
python scripts/check_mnist.py tmp/pytorch-examples
```

Open `outputs/mnist/index.html` and select **Flatten**. The two unpadded
convolutions shrink each side from 28 to 26 to 24 pixels. Pooling halves
that to 12, so `64 × 12 × 12 = 9,216` features enter the first linear layer.
The final `log_softmax` returns ten log-probabilities per image.

The generated `report.json` links all 13 nodes to source lines, including
the caller-supplied shape. All tensor shapes pass validation. The
[checker](../scripts/check_mnist.py) verifies the SHA-256 of `mnist/main.py`,
then independently rebuilds and compares `model.json` with the gallery graph.
The [demo film script](../scripts/launch_film.py) uses the source and generated
bundle. See the [PyTorch examples license](../docs/pytorch-license.txt).

## Break the model on purpose

The same checker runs a second experiment in a temporary directory on every CI build. It changes the second kernel from 3 × 3 to 5 × 5 and leaves the classifier alone. This is the CLI diagnostic from that copy.

```text
linear_8: expected 9216 input features, got 7744 (mnist/main.py:28 (layer defined at line 17))
```

The feature map now has width 22 before pooling and 11 after pooling. The first linear layer receives `64 × 11 × 11 = 7,744` features. The checker updates the scratch copy to use 7,744 and verifies that the output returns to `[B, 10]`. No training run, weights or GPU are needed. A change that preserves shapes can still change model behavior.

The [grouped .arch version](../examples/gallery/mnist.arch) adds three presentation blocks. A [regression test](../tests/test_language.py) compares all 13 operations and their inferred output shapes with the direct import.

[![Grouped model with inferred dimensions](diagrams/mnist.svg)](https://ana7ol.github.io/architecture_Master/mnist/)
