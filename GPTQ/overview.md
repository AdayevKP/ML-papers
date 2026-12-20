## Paper
Title: GPTQ: ACCURATE POST-TRAINING QUANTIZATION FOR GENERATIVE PRE-TRAINED TRANSFORMERS <br>
Link: https://arxiv.org/abs/2210.17323 <br>
Year: 2023 <br>

## Idea

The problem is that accurate quantization methods are not suitable for LLMs due to their size and simple quantization to the nearest value doesn't perform well on extreme quantizations case - 4, 3 bits quantization.
The paper suggests using a SOTA post-training, layer-by-layer quantization approach for large language models, which can be stated as an optimization problem $`{\mathrm{argmin}_{\widehat{W}} \Vert WX - \widehat{W}X \Vert_2^2}`$, where $\widehat{W}$ are the quantized weights.

The paper's idea is based on [OBQ](../OptimalBrainCompression/OBQ-overview.md) 
algorithm from [Optimal Brain Compression paper](https://arxiv.org/abs/2208.11580).
They apply several modifications to it, so it can run on extremely large language models.
Original OBQ algorithm has $O(d_{\text{row}} \cdot d_{\text{col}}^3)$ complexity, so applying it to LLMs is very expensive.
The suggested algorithm runs in 
$`O(\max\lbrace d_{\text{row}} \cdot d_{\text{col}}^2, d_{\text{col}}^3 \rbrace)`$ 
time and also uses several techniques for better GPU utilization and faster 
$`H^{-1}`$ calculations

## Contributions
Using the OBQ algorithm as a baseline, they suggest several modifications to it.

Modifications:
1) Update the weights in a row in a non-greedy order. 
Original OBQ changes the weights in a row in a greedy order. The GPTQ authors found that on large models any fixed order performs well. The suggested algorithm processes all columns in order from $`0`$ to $`d_{col}`$.
In GPTQ the weights of each column change simultaneously in all rows, so there is no need for storing and re-computing 
$`H^{-1}_{-p}`$ for each row. Hence the inverse Hessian is updated only $d_{col}$ times instead of $d_{col}*d_{row}$ times  

2) Address the memory-throughput bottleneck. Updating the matrices at each step uses few FLOPs and a lot of memory, so this operation is highly memory-bound on GPU. 
The solution is to update $`W`$ in blocks (of 128 columns). This is based on the fact that the current update does not depend on later columns. So the columns in the current block are updated at each step and after the current block is finished, all remaining columns are updated simultaneously, which leads to better GPU utilization

3) Calculating the inverse Hessian.
First, $`\mathbf{H}^{-1} = (2\mathbf{X}\mathbf{X}^\top + \lambda\mathbf{I})^{-1}`$, where a small $`\lambda\mathbf{I}`$ ($`\lambda`$ = 1% of the average diagonal value) is added for numerical stability.
Second, $`\mathbf{H}^{-1}`$ may become indefinite, which leads to bad quantization; this almost certainly happens in at least a few layers of large models. So all values can be precomputed with numerically stable Cholesky decomposition:
$`\mathbf{H}^{-1} \leftarrow \mathrm{Cholesky}(\mathbf{H}^{-1})^\top`$ based on the fact that
row removal from $H^{-1}$ corresponds to taking a Cholesky decomposition (up to a per-row constant which cancels out in the calculation). So all required information is stored in the Cholesky factor, calculated upfront, so there is no need to recalculate $H^{-1}$ on each step. Moreover well optimized Cholesky CUDA kernel could be utilized for this task.


## Results
One-shot post-training quantization algorithm based on OBQ and suitable for LLMs.
Theoretical validations for some algorithm modifications.
Experimental validations of: some algorithm assumptions, quantization performance, accuracy of a quantized model.
Experimental comparison with other quantization algorithms

## Strengths

Comparison with direct rounding is important since it answers the question: is all the extra effort actually worth it compared to simple solution.

## Weaknesses

Paper explains how to recalculate $H$ in batches but next shows that this recalculations can be replaced with Cholesky. So block wise $H$ calculations explanation seems redundant and distracting from the main point.
