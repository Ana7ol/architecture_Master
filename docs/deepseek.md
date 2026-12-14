# Reconstruct the DeepSeek-V3 decoder

[Explore the graph](https://ana7ol.github.io/architecture_Master/deepseek/) · [Edit the .arch source](../examples/gallery/deepseek.arch) · [Inference code](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py) · [671B configuration](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/configs/config_671B.json)

[![Six stages from token IDs through the two repeated decoder stacks to vocabulary logits](diagrams/deepseek.svg)](https://ana7ol.github.io/architecture_Master/deepseek/)

I scanned the upstream inference directory and found `Transformer` on line 738. Direct import stopped at the `global` statement on line 757. The code also depends on runtime configuration, masks, mutable caches and dynamic routing. I read the model and its 671B configuration, then wrote the [diagram](../examples/gallery/deepseek.arch) with source references. This is a reconstruction of one inference path. I did not download weights or run the model.

## Reproduce the figures

```sh
archmaster build examples/gallery/deepseek.arch -o outputs/deepseek
archmaster render examples/gallery/deepseek.arch --focus sparse/second/kv --style pipeline -o outputs/kv.svg
archmaster render examples/gallery/deepseek.arch --focus sparse/moe --style pipeline -o outputs/experts.svg
```

In the explorer, open **MoE decoder**, then **Latent attention** and **Latent keys & values**. Change batch size and prompt length. The 512 latent coordinates stay fixed while the sequence axis changes. The model describes a single-rank prompt pass with `start_pos=0`, `T>1` and the explicit `naive` attention branch of the [reference implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L458-L497). The alternative absorbed implementation stores different intermediates. Neither incremental decoding nor training is modeled.

| Inspect | Shape or check |
| --- | --- |
| Embedding | `[B,T,7168]` enters 3 dense blocks and 58 MoE blocks. A single template describes attention in both stacks. |
| Query | 1,536 latent channels expand to 128 heads of 192 channels, each split into 128 content and 64 rotary channels. |
| Keys and values | 576 channels split into 512 latent and 64 shared rotary channels. Every head receives a 192-wide key and a 128-wide value. |
| Scores | The two einsums use equivalent head-first matrix products. The score tensor is `[B,128,T,T]`. The scale is `(1 + 0.1 × ln(40))² / √192` for the supplied defaults. |
| Dense feed-forward | The gated branches both expand to 18,432 features before the projection back to 7,168. |
| Sparse feed-forward | Eight active slots per token and one shared expert each have a 2,048-wide hidden state. The logical slot axis represents different selected weights. It does not imply a dense runtime allocation. |
| Readout | Final RMS normalization and last-token selection yield `[B,7168]`. The vocabulary projection returns `[B,129280]`. |

![MoE layer showing routed experts, mixing weights and the shared branch](diagrams/routing.svg)

The report covers 101 nodes in the compact graph. Three custom outputs have declared shapes. The [router](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L575-L598) uses biased scores to select four of the eight groups and then eight experts from 256. `picks` represents those IDs. `weights` gathers and normalizes the original affinities before scaling by 2.5. `slots` represents [sparse dispatch](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L679-L693). The compiler checks how those shapes combine downstream. It cannot verify the selected IDs, numerical routing, or fidelity to a changed upstream implementation.
