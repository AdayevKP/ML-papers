## Paper
Title: FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness <br>
Link: https://arxiv.org/abs/2205.14135 <br>
Year: 2022 <br>


The central part of this paper is IO efficient algorithm for calculating exact attention

## Idea:
Instead of trying approximations of attention for speed up training and inference of a 
transformers, authors decided to address compute-bound/memory-bound problem with calculations on GPU.
They are pointing out that attention calculation is a memory-bound GPU operation, so their
proposed solution is to take into account GPU architecture, to minimize slow GPU reads from HBM 
and utilize small SRAM memory.

Main algorithm idea is to split matrices QKV in blocks and calculate attention in blocks, 
instead of calculation full QK^T matrix, softmax, final attention with writing intermediate 
results to HBM.
With block calculations, intermediate results of a block stay on SRAM during calculations, which 
leads to reduced usage of HBM and thus to speed up in calculations and reduced memory usage.

## Contributions:
- IO aware and memory efficient Algorithm with described tiling and recomputation of the intermediate results
- Formulas for block wise softmax computations, with proposed statistics calculation
- Efficient algorithms for forward and backward paths computations
- Complexity analysis
- Block sparse version
- "provide a lower bound, showing that no exact attention algorithm can asymptotically 
improve on the number of HBM accesses over all SRAM sizes."


## Results:
Experiments that show improvements in:
- training speed
    bert - 15% faster (vs nvidia implementation)
    gpt - up to 3.5x (vs Huggingface) and 1.7x (vs megatron) speed up
- model speed up:
    long-range arena performance 2.4x and 2.8x with sparse-attention and better than all approximate
    attentions implementations
- models quality due to a longer context
    4x longer context an still 1.3x times faster than megatron
- they showed that despite FLOPS increases (due to additional recomputation), overall runtime gets smaller
- "first Transformer model that can achieve non-random performance on Path-X and Path-256"


## Strengths:
Proven algorithm with theoretical guarantees with measured impact and compared 
to SOTA models (details in Contributions section)
Noticeable increase in quality and speed up training and performance for transformer models with
exact attention calculation.
(see Results section)

Pointing 3 future directions, which as I can see in hindsight, led to more fascinating research:
- FlexAttention (MLSys 2025)
- FlashFFTConv (2023)
- Ring Attention (ICLR 2024)


## Weaknesses:
- implementation requires writing custom CUDA kernel which requires significant 
engineering effort (addressed in FlexAttention papers)
- no IO awareness on multiple GPUs, which is probably the most possible and important 
scenario for production environment


(The authors themselves point out first two weaknesses)

- not entirely clear why megatron and hugging face implementations were chosen for
a GPT-2 benchmarking. They said that it is the most popular implementation. Are they the fastest
implementations?
- Path-X and Path-256 still slightly above random chance (63% max for path-256)


## Open Questions
- benchmarking was done on one specific GPU architecture. It is clear that principle will 
be working for other GPUs but it is interesting to see whether the results change depending on exact 
GPU hardware

- there are no statements about compute-bound vs memory-bound calculations. Does FlashAttention
become a compute-bound instead of a memory-bound? Or is there still a gap? How big it is?