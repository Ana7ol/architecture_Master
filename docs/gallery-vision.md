# Three models, one shape check

Follow a patch through ViT, compare its attention with BERT, or inspect a U-Net
skip connection. Each graph was written from the cited papers and source code.
The renderer draws every view from the JSON. No PDF, model weights or network
access are needed after [installation](../README.md).

| Editable graph | Input | Output | Block to explore |
| --- | --- | --- | --- |
| [ViT-B/16](../examples/gallery/vit.json) | RGB image `[B, 3, 224, 224]` | Class logits `[B, 1000]` | `patches` |
| [BERT-base](../examples/gallery/bert.json) | Three ID tensors of shape `[B, T]` | Token features `[B, T, 768]` | `encoder/attention` |
| [U-Net](../examples/gallery/unet.json) | Grayscale tile `[B, 1, 572, 572]` | Pixel logits `[B, 2, 388, 388]` | `up4/merge` |

Run these commands from the repository root. Open the HTML locally to inspect
any block or generate a focused SVG for a paper or README.

```sh
mkdir -p outputs
archmaster render examples/gallery/vit.json -o outputs/vit.html
archmaster render examples/gallery/bert.json --style pipeline --focus encoder/attention -o outputs/attention.svg
archmaster render examples/gallery/unet.json --style pipeline --focus up4/merge -o outputs/merge.svg
archmaster validate examples/gallery/unet.json
```

`B` denotes batch size. All three examples describe inference and omit training
dropout, losses and data preprocessing. The `unchecked` field in the validation
report lists operations with declared output shapes. The
[gallery tests](../tests/test_gallery_vision.py) check those declarations against
the dimensions of the incoming tensors. They do not execute model weights.

## ViT-B/16 · Why 197 tokens?

Each side of the image contains 14 patches of 16 pixels. A permutation groups
each patch's pixels before flattening, giving 196 vectors of length
`16 × 16 × 3 = 768`. A learned linear projection preserves that width. The
learned class token goes first, bringing the sequence length to 197. The
class token and learned position vectors appear as inputs expanded across
the batch. [Dosovitskiy et al., §3.1, pp. 3–4 and Table 1, p. 5](https://arxiv.org/pdf/2010.11929#page=3)

After the last encoder layer, `class_state` selects token zero
with shape `[B, 768]`. Layer normalization and a linear classifier follow.
This example pairs the [224-pixel pretraining resolution, Table 3](https://arxiv.org/pdf/2010.11929#page=13)
with a fine-tuning-style head for 1,000 ImageNet classes. It omits the
pretraining MLP head and any position interpolation for larger images.

## BERT-base · What changes inside an encoder?

The sequence length `T` includes `[CLS]` and `[SEP]`. Use unpadded sequences
with `T ≤ 512`. The shape checker treats `T` as symbolic and does not enforce
the cap. The three inputs expose WordPiece, segment and position IDs, including
the positions that an implementation can generate internally. The WordPiece
vocabulary depends on the checkpoint. The graph stops at the last hidden
states, with an identity node marking the output. It omits a padding mask,
pooling, pretraining heads and task-specific heads.
[Devlin et al., §3 and Fig. 2, pp. 3–5](https://arxiv.org/pdf/1810.04805#page=3)
and [Appendix A.2, p. 13](https://arxiv.org/pdf/1810.04805#page=13)

Both encoders show one layer repeated 12 times with separate weights. In
`encoder/attention`, three projections form queries, keys and values. Each
splits 768 channels into twelve heads of width 64. Each head divides its
scores by `√64` and applies softmax over keys. ViT scores have shape
`[B, 12, 197, 197]`. BERT attends in both directions over `[B, 12, T, T]`.
[ViT, Appendix A, Eqs. 5–8](https://arxiv.org/pdf/2010.11929#page=13)
and [BERT attention implementation](https://github.com/google-research/bert/blob/master/modeling.py#L614-L656)

The normalizations differ. ViT normalizes the input to each sublayer.
BERT normalizes the [sum of its embeddings](https://github.com/google-research/bert/blob/master/modeling.py#L465-L490)
and the [output of each residual addition](https://github.com/google-research/bert/blob/master/modeling.py#L788-L811).
Open `encoder/attention_skip` in both graphs to compare those paths.

## U-Net · Why crop the skip?

Each unpadded 3 × 3 convolution removes one pixel from each edge. Each encoder
stage contributes its output to the matching decoder stage **before** the next
pool. Four pools and five convolution pairs take the tile down to a 28 × 28
bottleneck with 1,024 channels. [Ronneberger et al., Fig. 1, p. 2](https://arxiv.org/pdf/1505.04597#page=2)
and [§2, p. 4](https://arxiv.org/pdf/1505.04597#page=4)

| Merge block | Skip side | Up-convolved side | Crop per edge | Channels after concatenation | Side after both convolutions |
| --- | ---: | ---: | ---: | ---: | ---: |
| `up4/merge` | 64 | 56 | 4 | 1,024 | 52 |
| `up3/merge` | 136 | 104 | 16 | 512 | 100 |
| `up2/merge` | 280 | 200 | 40 | 256 | 196 |
| `up1/merge` | 568 | 392 | 88 | 128 | 388 |

Each merge declares two custom operations. The 2 × 2 up-convolution doubles
the spatial dimensions and halves the channel count. The skip uses a centered
crop, splitting the difference equally between opposing edges. The graph then
checks the concatenation, both convolution–ReLU pairs, and the final 1 × 1
classifier. The output covers one tile, before any softmax or tile stitching.
