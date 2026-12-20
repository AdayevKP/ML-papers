OBQ algorithm form [Optimal Brain Compression paper](https://arxiv.org/abs/2208.11580)

## Idea

The Optimal Brain Quantization (OBQ) algorithm is based on the Optimal Brain Surgeon (OBS) framework. OBQ uses a specific
layer-wise variation of OBS, which suggests pruning one network layer at a time by solving a quadratic-form minimization problem:<br>

$$
\mathrm{argmin}_{\widehat{W}_\ell}
\lVert W_\ell X_\ell - \widehat{W}_\ell X_\ell\rVert_2^2 \text{s.t.} \quad \mathcal{C}(\widehat{W}_\ell) > C,
$$

where $`\widehat{W}_\ell`$ are the pruned weights, $`X_\ell`$ is the calibration input, and $`W_\ell`$ are the original weights of
layer $`\ell`$.

The exact solution (for removing one weight) is:

$$w_p = \mathrm{argmin}_{w_p} \frac{w_p^2}{[H^{-1}]_{pp}}, \quad\delta_p = -\frac{w_p}{[H^{-1}]_{pp}} \cdot H^{-1}_{:,p}$$

Idea: at each step, choose a weight $w_p$ to prune and compensate all remaining weights with
$`\delta_p`$ to minimize the error.

Consider the formulas:

$$E(\hat w) = \lVert wX - \hat w X \rVert^2 = \lVert \delta X \rVert^2 = \delta \,(X X^\top)\, \delta^\top$$

$$\nabla E = 2\, X X^\top \delta^\top, \qquad H = \nabla^2 E = 2\, X X^\top$$

The constraints $`{\mathcal{C}(\widehat{W}_\ell) > C}`$ per row at each step are assumed to be
$`(e_{p}^\top \delta_p - (-w_p)) = 0`$,
which means that $w_p$ is zero after the update is applied to $w$.

The Lagrangian for the minimization task can be written as follows:

$$L(\delta_p, \lambda) = \delta_p^\top H \delta_p + \lambda(e_{p}^\top \delta_p - (-w_p))$$

In OBQ, the constraint is replaced with $(e_{p}^\top \delta_p - (\mathrm{quant}(w_p) - w_p)) = 0$, which means that $w$ is quantized exactly onto a quantization grid, so the Lagrangian becomes:

$$L(\delta_p, \lambda) = \delta_p^\top H \delta_p + \lambda(e_{p}^\top \delta_p - (\mathrm{quant}(w_p) - w_p))$$

and the OBS solution formulas then become:

$$w_p = \mathrm{argmin}_{w_p} \frac{(\mathrm{quant}(w_p) - w_p)^2}{[H^{-1}]_{pp}}, \quad
\delta_p = -\frac{w_p - \mathrm{quant}(w_p)}{[H^{-1}]_{pp}} \cdot H^{-1}_{:,p}.$$

Then they show that pruning or quantizing one weight affects only the error in its own row, so all
rows can be handled independently. This follows from the fact that

$$\lVert W X - \widehat{W} X\rVert_2^2 = \sum_{i=1}^{d_{\text{row}}} \lVert W_{i,:}X - \widehat{W}_{i,:}X\rVert_2^2.$$

The next step avoids recalculating the inverse Hessian at each step of the algorithm. They suggest the formula

$$H_{-p}^{-1} = \left(H^{-1} - \frac{1}{[H^{-1}]_{pp}} H^{-1}_{:,p} H^{-1}_{p,:}\right)_{-p}$$

where $H_{-p}^{-1}$ is the inverse Hessian with row and column $p$ removed. Since weight $p$ has already been pruned, there is no need
to consider it for compensation in the next steps.

So the algorithm is as follows:
- For each row:
    - greedily choose $w_p$ using the quantization formula above
    - update the remaining weights with $`\delta_p`$
    - update the inverse Hessian: $`H^{-1} = H_{-p}^{-1}`$ (where $`H^{-1}`$ is taken over the remaining, not yet quantized weights)
    - repeat for all weights in the row