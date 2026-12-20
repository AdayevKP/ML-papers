# Multi-codebook quantization (MCQ)

Used for ANN search

## Main Idea

Approximate a vector using the sum or concatenation of codewords picked from multiple codebooks


## Additive quantization (AQ)
[Paper link](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Babenko_Additive_Quantization_for_2014_CVPR_paper.html) 


### Idea

$`x \approx \sum_{m=1}^{M} c^m(i_m), \quad i_m \in 1..K`$
Where $M$ is the number of codebooks, $K$ is the size of each codebook

$x$ is then represented as $`(i_1, i_2, ..., i_M)`$


$x$ is encoded by minimizing encoding error: $`E(i_1, i_2, \ldots i_m) = \lVert x - \sum_{m=1}^{M} c^m(i_m) \rVert^2`$

In the original paper they solved it with a beam search.

### Codebooks learning
1) all assignment variables $i_1, i_2, ..., i_M$ for each vector are initialized randomly.
2) while encodings $x$ are fixed solve minimization task:

$$
\min_{\mathbf{C}} \Vert X - A\,\mathbf{C} \Vert_F^2
$$

where $`\mathbf{C} = \begin{pmatrix} c^1(1)^\top \\ \vdots \\ c^1(K)^\top \\ \vdots \\ c^M(1)^\top \\ \vdots \\ c^M(K)^\top \end{pmatrix} \in \mathbb{R}^{MK \times D}`$
and $`A_{j,\,(m-1)K + k} = a^j_{km}, \qquad A \in \{0,1\}^{n \times MK}`$. Each row of A has exactly M ones, one in each block of K entries, marking the codeword chosen from each codebook.


And this task splits into $D$ tasks one for each of the dimensions $d$: $`A\, \mathbf{c}_d = \mathbf{x}_d`$ which are solved in a least-squares sense in closed form

3) encode all vectors $x$ with codebooks and beam search
4) repeat steps 2-3

## Product quantization (PQ)
[Paper](https://paper-notes.zhjwpku.com/assets/pdfs/Product_Quantization_for_Nearest_Neighbor_Search.pdf)

### Idea

$D$ - vector $x$ dimension, $D^* = D/m$ and $D$ is multiple of $m$.

$`\underbrace{x_1, \ldots, x_{D^*}}_{u_1(x)}, \ldots, \underbrace{x_{D-D^*+1}, \ldots, x_D}_{u_m(x)} \rightarrow q_1\bigl(u_1(x)\bigr), \ldots, q_m\bigl(u_m(x)\bigr)`$

There are $m$ codebooks $C$ and 

$`q(x) = \arg\min_{c_i \in \mathcal{C}} d(x, c_i)`$

Where $C$ is one of $m$ codebooks and $c_i$ is the codebook centroid nearest to $x$ ,
in terms of the Euclidean distance.


### Codebooks learning
Codebooks $C_j$ is learned by clustering all respective $u_j(x)$ subvectors and finding clusters's centroids. 

As a result quantized vector $x$ is stored as a vector of a centroid indices for each codebook:
$`(i_1, i_2, ..., i_m)`$ and each index can be stored in one byte (if there is no more than 256 centroids per codebook)

## AQ vs PQ

**From A. Babenko, V. Lempitsky AQ**<br />
<img src="./image.png" width="50%">


# Second-order, layer-wise Post-Training Quantization (PTQ) methods
## Main idea
Quantize a trained network:
- quantize one layer at a time 
- choosing quantized weights that gives least error on each layer's outputs on a small calibration set 
- use the Hessian of that layer-wise error to compensate each quantization error by adjusting the weights that haven't been quantized yet.

## OBQ
[../OptimalBrainCompression/OBQ-overview.md](../OptimalBrainCompression/OBQ-overview.md)
## GPTQ
[../GPTQ/overview.md](../GPTQ/overview.md)


# Direct round-to-nearest (RTN)
TBD
