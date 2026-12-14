# Follow the tensors through GCN, sparse MoE and Mamba

These three graphs reconstruct inference paths from published equations and model settings.
Every node has an evidence note. The examples render offline from JSON, without weights,
datasets or images from the papers.

Run from the [installed checkout](../README.md). Open the HTML files locally and double-click
a block to see its operations. The last command exports one block as a standalone diagram.

```sh
mkdir -p outputs
archmaster render examples/gallery/gcn.json -o outputs/gcn.html
archmaster render examples/gallery/moe.json -o outputs/moe.html
archmaster render examples/gallery/mamba.json -o outputs/mamba.html
archmaster render examples/gallery/mamba.json --style pipeline --focus content/ssm -o outputs/scan.svg
```

Use `archmaster validate examples/gallery/moe.json` to see which operations use declared shapes.
For a [custom operation](graph.md#supported-operations), the validator trusts its output dimensions
and checks subsequent supported operations. It never evaluates weights, indices or tensor values.

## GCN on Cora

[Open the graph](../examples/gallery/gcn.json) and follow both arrows out of **Normalized graph**.
Each layer aggregates over the same neighborhood. With self-loops included, the paper itself
contributes to its own prediction.

The graph uses the [two-layer classifier in Kipf and Welling, Eq. 9](https://arxiv.org/pdf/1609.02907#page=3),
[Cora's dimensions from Table 1](https://arxiv.org/pdf/1609.02907#page=5)
and [16 hidden units](https://arxiv.org/pdf/1609.02907#page=7).
In `hidden/messages`, each of 2,708 papers projects from 1,433 features to 16. The graph
then aggregates these vectors before ReLU. The second projection reduces the width to seven.
A second aggregation and row-wise softmax give one distribution per paper.

Both matrix products use a precomputed, symmetrically normalized adjacency
$\tilde D^{-1/2} (A + I) \tilde D^{-1/2}$, where $\tilde D$ counts degrees after adding self-loops to the
undirected graph. Its `[2708, 2708]` shape describes logical axes. Storage may be sparse.
Associativity lets us project before aggregation. All layer shapes are inferred from the
two inputs and projection widths. Preprocessing, training dropout and the loss are omitted.

## Sparse MoE with four active experts

[Open the graph](../examples/gallery/moe.json) and compare the two outputs of **Top-4 router**.
A token gets 32 scores but only four expert indices. The same four indices order the mixing
weights and the expert vectors. This example follows [Shazeer et al., Eqs. 1–5](https://arxiv.org/pdf/1701.06538#page=3)
and the [flat MoE-32 experiment in Appendix C.1](https://arxiv.org/pdf/1701.06538#page=14).

With batch size `B` and sequence length `T`, the weighted sum contracts just the slot axis.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `row` | `[B, T, 1, 4]` | Softmax over four retained scores, reshaped for matrix multiplication. |
| `values` | `[B, T, 4, 512]` | One output vector per active expert. |
| `mix` | `[B, T, 1, 512]` | Weighted sum over the four slots for each token. |

Open `experts/mlp` to see the shared **shape** of the independently weighted experts
(512 → 1,024 → 512, with ReLU). The logical slots hide physical packing and device transfers.
The custom nodes `indices`, `selected` and `dispatch` declare selection, gathering and routing.
The graph cannot verify which expert parameters are used or whether indices match at runtime.

The layer applies sigmoid and adds the residual. This inference example uses clean router
scores and omits dropout, training losses and the surrounding LSTMs.

## Mamba selective state-space block

[Open the graph](../examples/gallery/mamba.json) at `content/ssm` to compare **Input map B**,
**Readout C** and **Time steps**. The first two outputs each have 16 entries per position.
The time-step signal starts as a scalar and expands to 2,048 channel-specific steps.

This example combines [Gu and Dao's block design in §3.4 and Figure 3](https://arxiv.org/pdf/2312.00752#page=7)
with [the scalar parameterization in §3.2 and Algorithm 2](https://arxiv.org/pdf/2312.00752#page=5).
It borrows [width 1,024 and state size 16 from the benchmark](https://arxiv.org/pdf/2312.00752#page=36)
and doubles the width inside the mixer. It illustrates one block with pre-LayerNorm.
The optional inner normalization and the surrounding language model are omitted.

For batch size `B` and length `L`, the scan consumes the local sequence, the two
`[B, L, 16]` maps and the `[B, L, 2048]` time steps. The hidden state at one time step
has shape `[B, 2048, 16]`. The scan returns `[B, L, 2048]` to the gate.
This distinction keeps the state axis out of the residual stream.

Three custom nodes explicitly declare shapes. `local` assumes a length-preserving
causal convolution followed by SiLU. `delta` combines broadcasting, learned offsets and
softplus. `scan` encapsulates the learned transition parameters, discretization, recurrence
and readout. `silu` and `product` express the parallel activation and elementwise gating.
The output projection restores width 1,024 before the residual sum.
