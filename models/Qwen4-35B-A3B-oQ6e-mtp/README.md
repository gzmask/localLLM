---
library_name: mlx
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- mlx
- oq
- quantized
- qwen4_moe
- mtp
---

# Qwen4-35B-A3B-oQ6e-mtp

> [!NOTE]
> Updated on 2026-12-07 with the new MTP weights from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Only the MTP head changed, so outputs stay the same and MTP decoding is faster.

> [!WARNING]
> This model needs Trust Remote Code. Its tokenizer and chat rendering run Python code shipped in this repository, so turn on Trust Remote Code for this model before loading it.

| Loading mode | Weights in memory |
|---|---|
| N-gram table in memory (default) | 48.7 GB / 45.4 GiB |
| SSD N-gram Offload on | 30.8 GB / 28.7 GiB |

The 17.9 GB n-gram table can stay on SSD with the SSD N-gram Offload model setting in oMLX, which reads only the rows each token needs. KV cache and runtime buffers come on top of these numbers.

This model was quantized using [oQ](https://github.com/jundot/omlx) (oMLX v0.8.5) mixed-precision quantization with improved oQe ([jundot/omlx#4930](https://github.com/jundot/omlx/pull/4930)) and oQe rounding refinement ([jundot/omlx#5292](https://github.com/jundot/omlx/pull/5292)).

A mixed-precision MLX checkpoint of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), a mixture-of-experts vision-language model with 35B parameters and 3B activated, plus a 20B n-gram embedding and a 2B MTP module, that pairs Gated DeltaNet with Qwen Sparse Attention (QSA) and uses Gated Residual streams. It includes the language model, the n-gram embedding, the vision encoder and the multi-token prediction (MTP) head.

Quantization scales and biases and the remaining unquantized tensors, including the vision encoder, are stored in BF16.

The effective average is 6.665 bits/weight for the language backbone and 6.859 bits/weight for the complete checkpoint.

## Quantization and Bit Distribution

oQ6e allocates bits by measured layer sensitivity, then rounds each group with an importance matrix (1024 samples x 512 tokens) and a weighted least-squares refit of its scale and bias. The n-gram table is quantized by its own policy, at no less than 4 bits, outside the bit budget of the resident weights.

| Storage format | Logical weights | Share of total | Tensor storage | Effective bits/weight |
|---|---|---|---|---|
| Affine 6-bit, group 64 | 33.018B | 58.106% | 24.984 GiB | 6.50 |
| Affine 8-bit, group 128 | 0.129B | 0.227% | 0.124 GiB | 8.25 |
| Affine 8-bit, group 64 | 2.726B | 4.798% | 2.698 GiB | 8.50 |
| I64 | 0.000B | 0.000% | 0.000 GiB | 64.00 |
| BF16 | 0.470B | 0.827% | 0.875 GiB | 16.00 |
| N-gram affine 6-bit, group 32 | 20.480B | 36.042% | 16.690 GiB | 7.00 |
| **Total** | **56.823B** | **100%** | **45.371 GiB** | **6.859** |

## Storage Breakdown

| Component | Logical weights | Storage |
|---|---|---|
| Language backbone | 35.038B | 29.192 GB / 27.187 GiB |
| N-gram embedding | 20.480B | 17.920 GB / 16.690 GiB |
| Vision encoder | 0.447B | 0.893 GB / 0.832 GiB |
| MTP head | 0.859B | 0.711 GB / 0.663 GiB |
| **Total** | **56.823B** | **48.717 GB / 45.371 GiB** |

## License

Apache 2.0, following the source model.
