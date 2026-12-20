My progress in reading ML research papers.

Mostly interested in:

- efficient, large-scale, GPU-intensive machine learning: memory and IO-aware algorithms, GPU kernels
- model compression and memory-efficient optimization.
- graph neural networks

## Basic sources

Yandex ML Handbook: https://contest.yandex.ru/tracks/ml/ <br>
GPU glossary: https://modal.com/gpu-glossary <br>
Understanding deep learning book: https://udlbook.github.io/udlbook/ <br>
Dive into deep learning: https://d2l.ai/ <br>

## Papers

| Paper                                             | Status      | Requires                                                                         | Link                                                                                                                           | Overview                                                                |
| ------------------------------------------------- | ----------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| Attention Is All You Need (2017)                  | ✅ Read     | Handbook 6.2–6.3                                                                 | https://arxiv.org/abs/1706.03762                                                                                               | TODO                                                                    |
| FlashAttention (2022)                             | ✅ Read     | Attention Is All You Need                                                        | https://arxiv.org/abs/2205.14135                                                                                               | [paper overview](./FlashAttention/overview.md)                          |
| [Yandex] On Efficient Scaling of GNNs (ICML 2026) | ✏️ Overview | FlashAttention, Handbook 6.4, Understanding deep learning: Chapter 13            | https://arxiv.org/abs/2605.31500                                                                                               |                                                                         |
| AdamW / Decoupled Weight Decay (2019)             | To read     | Handbook 14, ADAM                                                                | https://arxiv.org/abs/1711.05101                                                                                               |                                                                         |
| ADAM (ICLR 2015)                                  | To read     | Handbook 14                                                                      | https://arxiv.org/abs/1412.6980                                                                                                |                                                                         |
| GaLore (ICML 2024)                                | To read     | AdamW, Handbook 14                                                               | https://arxiv.org/abs/2403.03507                                                                                               |                                                                         |
| [Yandex] FRUGAL (ICML 2025)                       | To read     | GaLore, AdamW, Handbook 14–15                                                    | https://arxiv.org/abs/2411.07837                                                                                               |                                                                         |
| Optimal Brain Compression (2022) (only OBQ)       | ✅ Read     | Handbook 14.3, Handbook 16, Quantization basics                                  | https://arxiv.org/abs/2208.11580                                                                                               | [OBQ overview](./OptimalBrainCompression/OBQ-overview.md)               |
| GPTQ (2023)                                       | ✏️ Overview | OBQ, Attention Is All You Need                                                   | https://arxiv.org/abs/2210.17323                                                                                               | [paper overview](./GPTQ/overview.md)                                    |
| Additive Quantization (2014)                      | ✅ Read     | ---                                                                              | [link](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Babenko_Additive_Quantization_for_2014_CVPR_paper.html) | [AQ overview](./Quantization/quantizations.md#additive-quantization-aq) |
| [Yandex] AQLM (ICML 2024)                         | ✏️ Overview | Additive Quantization, GPTQ, Dive into deep learning: 8.6.2, 8.6.3 (beam search) | https://arxiv.org/abs/2401.06118                                                                                               |                                                                         |
| FlexAttention (MLSys 2025)                        | To read     | FlashAttention                                                                   | https://arxiv.org/abs/2412.05496                                                                                               |                                                                         |
| FlashFFTConv (2023)                               | To read     | FlashAttention                                                                   | https://arxiv.org/abs/2311.05908                                                                                               |                                                                         |
| Ring Attention (ICLR 2024)                        | To read     | FlashAttention                                                                   | https://arxiv.org/abs/2310.01889                                                                                               |                                                                         |
