# Reconstruct two models from papers

Each JSON file describes a forward pass. Nodes carry operations, inputs and selected
`evidence` notes. The renderer draws every box, arrow and dimension from the graph.
You can edit and render these examples offline without either PDF.

Run these commands from the repository root after [installation](../README.md).

```sh
mkdir -p outputs
archmaster validate examples/transformer.json
archmaster render examples/transformer.json -o outputs/transformer.svg
archmaster render examples/transformer.json --depth 1 -o outputs/sublayers.svg
archmaster render examples/transformer.json --focus decoder/cross -o outputs/cross.svg

archmaster validate examples/resnet.json
archmaster render examples/resnet.json -o outputs/resnet.svg
archmaster render examples/resnet.json --focus conv3/transition -o outputs/transition.png
```

## Transformer

[Vaswani et al., *Attention Is All You Need*, pp. 3–7](https://arxiv.org/pdf/1706.03762#page=3)
→ [transformer.json](transformer.json)

The base model has six encoder layers and six decoder layers. Each sublayer
adds its input through a residual connection, then applies layer normalization
(§3.1). Repeats use the previous layer's output as the next state. Every decoder
layer also reads the same final encoder output.

Follow `decoder/cross` to see why source and target lengths need distinct symbols.
`B` is the batch size, `S` the source length and `T` the target length. For example,
with 13 source tokens and 17 target tokens each head scores a **17 × 13** matrix.

| Node | Output | Reason |
| --- | --- | --- |
| `cross_q` | `[B, 8, T, 64]` | Decoder states supply queries. |
| `cross_kt` | `[B, 8, 64, S]` | Encoder states supply transposed keys. |
| `cross_scores` | `[B, 8, T, S]` | Multiply Q by Kᵀ, then scale by 1/8 and apply softmax over S. |
| `cross_context` | `[B, 8, T, 64]` | Multiply weights by encoder values. |
| `cross_out` | `[B, T, 512]` | Concatenate eight heads and project back to model width. |

The graph packs each set of eight learned projections into one 512-wide linear
map (§3.2). The decoder's self-attention applies a causal mask before softmax.
The feed-forward width is 2048 (§3.3). The example uses the English–French
vocabulary of 32,000 word pieces (§5.1). The two embeddings and output projection
share weights in the paper (§3.4). The graph records this in an evidence note.
Position tensors represent precomputed sinusoidal encodings expanded over the batch
(§3.5). The example assumes unpadded sequences and omits training dropout.

## ResNet-34

[He et al., *Deep Residual Learning for Image Recognition*, pp. 3–6](https://arxiv.org/pdf/1512.03385#page=3)
→ [resnet.json](resnet.json)

Starting with one `[B, 3, 224, 224]` input, the graph follows the 34-layer column
of Table 1 and uses projection shortcuts where dimensions change (option B,
§3.3 and Table 3). The main path has one stem convolution, 16 two-convolution
blocks and one classifier. The three shortcut projections sit outside that count.

| Block | Downsampling blocks | Identity shortcut blocks | Output |
| --- | ---: | ---: | --- |
| `conv2` | 0 | 3 | `[B, 64, 56, 56]` |
| `conv3` | 1 | 3 | `[B, 128, 28, 28]` |
| `conv4` | 1 | 5 | `[B, 256, 14, 14]` |
| `conv5` | 1 | 2 | `[B, 512, 7, 7]` |

In `conv3/transition`, the first 3 × 3 convolution and the 1 × 1 shortcut both
use stride 2. Each path must reach `[B, 128, 28, 28]` before addition. Batch
normalization follows every convolution and ReLU follows the residual sum
(§§3.2–3.4). The example chooses symmetric padding of 3 for the 7 × 7 stem,
1 for 3 × 3 kernels and 0 for 1 × 1 kernels to reproduce the table's sizes.

**Try a deliberate error.** Copy the graph, change the stride of
`conv3_down_proj` to 1, and validate the copy. The shortcut now retains a 56 × 56
map, so the addition at `conv3_down_add` must fail.

## Ask an agent to start from a source

Save a PDF or image in the agent's allowed workspace. Try this prompt with
the [source inspection tools](../docs/sources.md).

> Read pages 3–7 of transformer.pdf. Build a fresh JSON graph from the text,
> equations and figure labels. Preserve independent source and target lengths.
> Cite evidence for every width and repeat count. Validate the graph, render
> an overview, then expand only the decoder's cross-attention. Explain any
> choices that the source leaves open.

For an image-only exercise, supply a screenshot of the residual network on
page 4 and ask the agent to list the details it cannot establish. The dashed
shortcuts mark dimension changes. Choosing zero padding or a learned projection
requires the paper's surrounding discussion or a stated assumption.
