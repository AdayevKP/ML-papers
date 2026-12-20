## Paper
Title: Extreme Compression of Large Language Models via Additive Quantization
Link: https://arxiv.org/abs/2401.06118
Year: 2024

## Idea

Apply [AQ](../Quantization/quantizations.md#additive-quantization-aq) algorithm to a large models weight quantization. 
Previously AQ was used for ANN search. 
In comparison to AQ where the task stated as minimizing quantization error on vectors themselves, in AQLM
task is stated as minimizing model's layer output error (similar to [OBQ](../OptimalBrainCompression/OBQ-overview.md)):
$$\arg\min_{\widehat{\mathbf{W}}} \lVert \mathbf{W}\mathbf{X} - \widehat{\mathbf{W}}\mathbf{X} \rVert_2^2.$$

where $`\widehat{W}`$ are the quantized weights

Each row of the $`W`$ is split into group with $g$ consecutive elements and each of these vectors
then encoded with AQ and codebooks $`C_1, \ldots, C_M,`$ with $2^B$ vectors each.

Each row then encoded as follows 

$$
\widehat{\mathbf{W}}_i = \sum_{m=1}^{M} C_m b_{i,1,m} \oplus \ldots \oplus \sum_{m=1}^{M} C_m b_{i,d_{in}/g,m},
$$

$`\oplus`$ - concatenation operation and $b_m$ - one-hot encoding vector that chooses one vector from each book

When learning codebooks and quantization, algorithm alternates between updating $b$ and $`C_1, \ldots, C_M,`$ codebooks.

## Contributions
### AQLM algorithm
#### 0. Initialization
Codes $b$ and codebooks via residual K-means: 
- run clustering on weight groups
- find nearest cluster centroid to the each group
- calculate error $r = x - c$, $x$ - group, $c$ - centroid
- repeat same steps for errors

Scale initialized as: $`s_i := \lVert \mathbf{W}_i \rVert_2`$

#### 1. Codes $b$ beam search
Stated minimization problem can be reformulated as MAP
inference in a Markov Random Field for the variable $b$. Which can't be solved exactly, so the beam-search was used similarly to AQ

#### 2. Codebooks update
Optimized with full-batch gradient descent via Adam optimizer with squared loss:

$$\lVert \mathbf{W}\mathbf{X} - \widehat{\mathbf{W}}\mathbf{X} \rVert_2^2 = \lVert (\mathbf{W} - \widehat{\mathbf{W}})\mathbf{X} \rVert_2^2 = \left\langle (\mathbf{W} - \widehat{\mathbf{W}})\mathbf{X}\mathbf{X}^T, (\mathbf{W} - \widehat{\mathbf{W}}) \right\rangle_F$$

It was chosen because dimensions are not independent (unlike in AQ) and exact solution would be hard to compute, 
so for the sake of simplicity iterative approach was chosen

Per unit scales $s_i$ are learned here too (note: $`\hat{g_{ij}} = s_i \sum_{m=1}^{M} C_m b_{i,j,m} \in \mathbb{R}^{g}`$ )

#### 3. Fine-tuning
Quantize all linear layers within a single transformer block, back propagate using calibration data and Adam 
with loss: $`\lVert \mathrm{block}(\mathbf{X}_{block}) - \mathbf{Y}_{block} \rVert^2`$
On this step codebooks, scale parameter and all non quantized parameters in transformer block are updated and $b$ is fixed.
Motivation: full model fine tuning is expensive, so they choose middle ground of per block fine-tuning.


### Experiments
- compare (perplexity and accuracy) AQLM on LLAMA2 model on 2-3bit avg quantization with SOTA PTQ: GPTQ, SpQR, QuIP . 
- experiments on end-to-end fine-tuning 
- inference speed experiments

### Ablation study
Checks effects of:
- Initialization
- Number of calibration samples
- Number of codebooks vs groups
- Fine-tuning

### Other
- Created custom kernels for GPU/CPU inference

## Results


## Strengths


## Weaknesses


## Open Questions

There is no direct justification on why row vectors split into groups of chosen sizes.
Despite the fact that there is ablation on group size, but with no direct conclusion on 
resulting quantized model speed, and tradeoffs depending on group size