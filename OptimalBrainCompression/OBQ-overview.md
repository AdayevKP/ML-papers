## Idea

Optimal brain quantization algorithm is based on OBS (optimal brain surgeon) framework, OBQ uses specific
layer wise compression OBS variation, which suggest  pruning one network layer at a time by solving quadratic form minimization problem
$$\operatorname{argmin}_{\widehat{\mathbf{W}}_\ell} \quad
\|\mathbf{W}_\ell \mathbf{X}_\ell - \widehat{\mathbf{W}}_\ell \mathbf{X}_\ell\|_2^2
\quad \text{s.t.} \quad
\mathcal{C}(\widehat{\mathbf{W}}_\ell) > C.$$

where $\widehat{\mathbf{W}_\ell}$ are pruned weights, $X_\ell$ calibration input, $\mathbf{W}_\ell$ original weights of
a layer $\ell$

with exact solutions (for removing one weight)
$$w_p = \operatorname{argmin}_{w_p} \frac{w_p^2}{[\mathbf{H}^{-1}]_{pp}}, \quad
\boldsymbol{\delta_p} = -\frac{w_p}{[\mathbf{H}^{-1}]_{pp}} \cdot \mathbf{H}^{-1}_{:,p}$$

Idea: on each step choose weight  $w_p$ pruning and compensate all remaining weights with 
$\boldsymbol{\delta_p}$ to minimize error

Consider formulas:
$$E(\hat w) = \| wX - \hat w X \|^2 = \| \delta X \|^2 = \delta \,(X X^\top)\, \delta^\top$$
$$\nabla E = 2\, X X^\top \delta^\top, \qquad H = \nabla^2 E = 2\, X X^\top$$
and constraints $\mathcal{C}(\widehat{\mathbf{W}}_\ell) > C$ per row for each step are assumed to be 
$(\mathbf{e}_{\mathbf{p}}^\top \boldsymbol{\delta_p} - (-w_p)) = 0$ 
which means that $w_p$ is zero after applying the update to $w$.

Lagrangian for minimization task can be written like so:
$$L(\boldsymbol{\delta_p}, \lambda) = \boldsymbol{\delta}_{\mathbf{p}}^\top \mathbf{H} \boldsymbol{\delta_p} + \lambda(\mathbf{e}_{\mathbf{p}}^\top \boldsymbol{\delta_p} - (-w_p))$$

In OBQ they replace constraint with $(\mathbf{e}_{\mathbf{p}}^\top \boldsymbol{\delta_p} - (\operatorname{quant}(w_p) - w_p) = 0$, which means that $w$ quantized exactly to some quantization grid, so the Lagrangian becomes:

$$L(\boldsymbol{\delta_p}, \lambda) = \boldsymbol{\delta}_{\mathbf{p}}^\top \mathbf{H} \boldsymbol{\delta_p} + \lambda(\mathbf{e}_{\mathbf{p}}^\top \boldsymbol{\delta_p} - (\operatorname{quant}(w_p) - w_p))$$

and OBS solution formulas then become:
$$w_p = \operatorname{argmin}_{w_p} \frac{(\operatorname{quant}(w_p) - w_p)^2}{[\mathbf{H}^{-1}]_{pp}}, \quad
\boldsymbol{\delta_p} = -\frac{w_p - \operatorname{quant}(w_p)}{[\mathbf{H}^{-1}]_{pp}} \cdot \mathbf{H}^{-1}_{:,p}.$$

Then they show that pruning/quantizing one weight affects only error in that exact row, so all
rows can be handled independently. This observation comes from the fact that 

$$\|\mathbf{W} \mathbf{X} - \widehat{\mathbf{W}} \mathbf{X}\|_2^2 = \sum_{i=1}^{d_{\text{row}}} \|\mathbf{W}_{\mathbf{i},:}\mathbf{X} - \widehat{\mathbf{W}}_{\mathbf{i},:}\mathbf{X}\|_2^2.$$

The next step is to not re-calculate inverse hessian for each step of the algorithm, they suggest formula

$$\mathbf{H}_{-p}^{-1} = \left(\mathbf{H}^{-1} - \frac{1}{[\mathbf{H}^{-1}]_{pp}} \mathbf{H}^{-1}_{:,p} \mathbf{H}^{-1}_{p,:}\right)_{-p}$$
Where $\mathbf{H}_{-p}^{-1}$ is an inverted hessian with $p$ col and row removed. Since weight $p$ has already been pruned, there is no need
to consider them for compensation on the next steps.

So algorithm is following:
- for each row 
    - make a greedy choice of $w_p$ by formula above for quantization
    - update remaining weights with $\delta_p$
    - update hessian $H^{-1} = H_{-p}^{-1}$ (where $H^{-1} for remaining not quantized weights$)
    - repeat for all weights in a row