## Additive quantization (AQ)
[Paper link](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Babenko_Additive_Quantization_for_2014_CVPR_paper.html) 


### idea

$`x \approx \sum_{m=1}^{M} c^m(i_m), \quad i_m \in 1..K`$
Where $M$ number of codebooks, $K$ size of each codebook

$x$ then represented as $`(i_1, i_2, ..., i_m)`$


$x$ encoded by minimizing encoding error: $`E(i_1, i_2, \ldots i_m) = \lVert x - \sum_{m=1}^{M} c^m(i_m) \rVert^2`$

In original paper they solved it with a beam search.

### Codebooks learning
1) initialize all codebooks. (In papers they said that their algorithm generalizes k-means. 
So i assume that all codebooks initialized as in k-means, by selecting random k clusters centroids for each of the $M$ codebooks)
And assignment variables $i_1, i_2, ..., i_m$ are initialized randomly.
2) encode all vectors $x$ with codebooks and beam search
3) while $x$ encoding is fixed solve minimization task:

$$
\min_{\mathbf{C}} \; \| X - A\,\mathbf{C} \|_F^2
$$
where is $`\mathbf{C} = \begin{pmatrix} c^1(1)^\top \\ \vdots \\ c^1(K)^\top \\ \vdots \\ c^M(1)^\top \\ \vdots \\ c^M(K)^\top \end{pmatrix} \in \mathbb{R}^{MK \times D}`$
and $`A_{j,\,(m-1)K + k} = a^j_{km}, \qquad A \in \{0,1\}^{n \times MK}`$. Each row of A has exactly M ones, one in each block of K entries, marking the codeword chosen from each codebook.


And this task split into $d$ tasks for each of the dimensions: $`A\, \mathbf{c}_d = \mathbf{x}_d`$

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