# Implicit bias of gradient-based training in ReLU and other homogeneous / piecewise-linear networks (shallow and deep)

**How these notes were verified (read first).** Every paper under "Cited Findings" was checked in this session by web search: its title, authors, year, venue and arXiv ID, plus the claims in its abstract. Direct fetches of arxiv.org and export.arxiv.org were blocked in this session (DNS/network allow-list), and the shared web-search budget ran out after about 40 verification queries. As a result:
- Many papers named in the brief could **not** be verified, mostly in grokking, mean-field/muP, multi-index models, AGOP, Bayesian-sampler/Occam, and robustness/reconstruction. They appear only in the **Gaps** subsections, tagged **[UNVERIFIED]** with bibliographic details from memory. **Do not cite them without checking.**
- A **(†)** marks a technical detail (exact formula, rate or assumption) that goes beyond the abstract text the search returned. It is my reading of the cited paper's main text, and its constants or exact form should be checked against the PDF before being quoted verbatim.

---

## Q1. Classification with exponential-tailed losses in homogeneous networks: margin maximization, KKT points, rank, quasi-homogeneity

### Takeaway
For L-homogeneous networks (ReLU or leaky-ReLU, no biases, convolution and max-pooling allowed) trained with gradient flow (GF) on exponential or logistic loss after the data are separated, the parameter direction converges (Ji & Telgarsky 2020). Its limit is a KKT point of the ℓ2 max-margin problem in parameter space (Lyu & Li 2020). In the infinite-width two-layer limit this becomes max-margin in the variation (F1) norm (Chizat & Bach 2020). But a KKT point need not be even a *local* max-margin solution for depth-2 ReLU networks (Vardi, Shamir & Srebro 2022). Which KKT point is reached is therefore decided by the dynamics, especially small-initialization early alignment. That selection produces concrete structure only in specific regimes:
- linear max-margin classifiers on symmetric data (Lyu et al. 2021);
- rank ≤ 2 or stable rank about 1 on nearly orthogonal high-dimensional data (Frei et al. 2023; Kou et al. 2023);
- low rank only for deep networks, with failure for shallow ones (Timor et al. 2023);
- asymmetric norms once biases, residual connections or normalization break homogeneity (Kunin et al. 2023).

### Cited Findings

**Lyu & Li (2020). "Gradient Descent Maximizes the Margin of Homogeneous Neural Networks." ICLR 2020. arXiv:1906.05890 (v1 June 2019; v4 Dec 2020). Authors: Kaifeng Lyu, Jian Li.**
- Setting: gradient flow and gradient descent on logistic or cross-entropy loss for homogeneous networks, "including fully-connected and convolutional neural networks with ReLU or LeakyReLU activations." — [arXiv](https://arxiv.org/abs/1906.05890v1); [ICLR 2020](https://iclr.cc/virtual_2020/poster_SJeLIgBKPS.html)
- Main claim: once the network fits the data, the normalized margin increases. Every limit point of the parameter direction points along a KKT point of a max-margin problem, i.e., GD/GF implicitly performs margin maximization. — [arXiv](https://arxiv.org/abs/1906.05890v1)
- Precise form (†):
  - Homogeneity: f(cθ; x) = c^L f(θ; x) for c > 0.
  - Normalized margin: γ̄(θ) = min_i y_i f(θ; x_i) / ‖θ‖₂^L.
  - Max-margin problem (P): min_θ ½‖θ‖₂² subject to y_i f(θ; x_i) ≥ 1 for all i.
  - Assumption: at some time t₀ the training loss is small enough that every training point is correctly classified.
  - Results after t₀: a smoothed normalized margin is non-decreasing; the loss decays as Θ(1/(t (log t)^{2−2/L})); the norm grows as ‖θ(t)‖ = Θ((log t)^{1/L}).
  - Every limit point of θ(t)/‖θ(t)‖ is a positive multiple of a KKT point of (P).
  - The GD result needs extra smoothness. — [arXiv](https://arxiv.org/abs/1906.05890v4)
- Practical caveat in the paper: with a constant learning rate the margin grows very slowly, and a tuned learning-rate schedule speeds it up. Experiments on MNIST and CIFAR-10. — [arXiv](https://arxiv.org/abs/1906.05890v1)
- Lyu & Li's result is commonly summarized as: "in homogeneous networks trained with the exponential or the logistic loss, gradient flow converges to a KKT point of the max margin problem in parameter space." — [Vardi, Shamir, Srebro 2022, arXiv](https://arxiv.org/abs/2110.02732v1)

**Ji & Telgarsky (2020). "Directional convergence and alignment in deep learning." NeurIPS 2020 (spotlight). arXiv:2006.06657. Authors: Ziwei Ji, Matus Telgarsky.**
- Directional convergence: "network weights learned by gradient flow converge in direction." Corollary: network predictions, training errors and the margin distribution also converge. — [NeurIPS 2020](https://neurips.cc/virtual/2020/poster/18788); [arXiv](https://arxiv.org/abs/2006.06657v1)
- Scope: deep homogeneous networks, including ReLU, max-pooling, linear and convolutional layers. No NTK or mean-field regime and no width or initialization requirements are needed, only *eventual perfect classification*. — [arXiv](https://arxiv.org/abs/2006.06657v1)
- Alignment: with locally Lipschitz gradients, the gradients also converge in direction and "asymptotically align with the gradient flow path." Consequences include margin maximization and convergence of saliency maps. — [NeurIPS 2020](https://neurips.cc/virtual/2020/poster/18788)
- Technique: unbounded nonsmooth Kurdyka–Łojasiewicz inequalities for functions definable in an o-minimal structure. — [arXiv](https://arxiv.org/abs/2006.06657v1)
- Together with Lyu & Li, this upgrades "limit points are KKT directions" to "the direction converges, and its limit is a KKT direction" (†). — [arXiv](https://arxiv.org/abs/2006.06657v1)

**Chizat & Bach (2020). "Implicit Bias of Gradient Descent for Wide Two-layer Neural Networks Trained with the Logistic Loss." COLT 2020, PMLR 125. arXiv:2002.04486. Authors: Lénaïc Chizat, Francis Bach.**
- Main claim: for infinitely wide two-layer networks with homogeneous activations, gradient flow on exponentially tailed losses converges to "a max-margin classifier in a non-Hilbertian space of functions." — [arXiv](https://arxiv.org/abs/2002.04486); [PMLR](https://proceedings.mlr.press/v125/chizat20a.html)
- Precise form (†):
  - The function space is the variation-norm (F1, Barron-type) space f(x) = ∫ a·σ(⟨w, x⟩) dμ(a, w), with ‖f‖_{F1} the infimum of the total variation of μ over such representations.
  - The limit classifier solves max_{‖f‖_{F1} ≤ 1} min_i y_i f(x_i).
  - The result assumes the Wasserstein gradient-flow direction converges. — [arXiv](https://arxiv.org/abs/2002.04486)
- Contrast: training only the output layer gives a kernel SVM (RKHS max-margin), which "lacks this adaptivity." — [arXiv](https://arxiv.org/abs/2002.04486)
- Limitations stated by the authors: the analysis is not quantitative in running time. Computational guarantees are proved only in simplified settings, through a link to online mirror descent. — [arXiv](https://arxiv.org/abs/2002.04486)
- Numerical experiments on ReLU networks support the claimed statistical benefits. — [PMLR](https://proceedings.mlr.press/v125/chizat20a.html)

**Vardi, Shamir & Srebro (2022). "On Margin Maximization in Linear and ReLU Networks." NeurIPS 2022. arXiv:2110.02732 (Oct 2021). Authors: Gal Vardi, Ohad Shamir, Nathan Srebro.**
- Fully connected linear networks of any depth: the KKT point is a **global** optimum of the max-margin problem. — [arXiv](https://arxiv.org/abs/2110.02732v1); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/f062da1973ac9ac61fc6d44dd7fa309f-Abstract.html)
- **Counterexample.** In fully connected depth-2 ReLU networks "the KKT point may not even be a local optimum" of the max-margin problem. The same holds for sparse and diagonal linear networks. — [arXiv](https://arxiv.org/abs/2110.02732v1)
- Weaker positive notion: for linear networks of depth m ≥ 2, including shared-weight networks, the KKT point is a global optimum of the *per-layer* max-margin problem. — [arXiv](https://arxiv.org/abs/2110.02732v1)
- Non-homogeneous networks: the normalized margin may strictly *decrease* over time. This answers an open question from Lyu & Li. — [arXiv](https://arxiv.org/abs/2110.02732v1)

**Lyu, Li, Wang & Arora (2021). "Gradient Descent on Two-layer Nets: Margin Maximization and Simplicity Bias." NeurIPS 2021. arXiv:2110.13905. Authors: Kaifeng Lyu, Zhiyuan Li, Runzhe Wang, Sanjeev Arora.**
- Positive: GF on two-layer leaky-ReLU networks reaches the **global** max-margin solution "for linearly separable and symmetric data, regardless of the width." — [arXiv](https://arxiv.org/abs/2110.13905)
- The result gives theoretical support to the empirical "simplicity bias" of SGD, which learns simple (near-linear) solutions early in training (Kalimeris et al. 2019). — [arXiv](https://arxiv.org/abs/2110.13905)
- Fragility: a small change to the data can make GF converge to a linear classifier with a suboptimal margin. — [arXiv](https://arxiv.org/abs/2110.13905); [NeurIPS](https://neurips.cc/virtual/2021/poster/26284)
- (†) The analysis uses small initialization. In the early phase neurons align with a few directions set by the data, which is the mechanism behind the simplicity bias, and in the symmetric case the global max-margin network is effectively linear. — [arXiv](https://arxiv.org/pdf/2110.13905)

**Frei, Vardi, Bartlett, Srebro & Hu (2023). "Implicit Bias in Leaky ReLU Networks Trained on High-Dimensional Data." ICLR 2023. arXiv:2210.07082. Authors: Spencer Frei, Gal Vardi, Peter L. Bartlett, Nathan Srebro, Wei Hu.**
- Setting: two-layer leaky-ReLU networks on nearly orthogonal training data, which is typical in high dimension and implies linear separability. — [arXiv](https://arxiv.org/abs/2210.07082?context=cs); [ICLR](https://iclr.cc/virtual/2023/poster/10729)
- GF: the trained network has **rank at most two** and a **linear decision boundary**. — [arXiv](https://arxiv.org/abs/2210.07082?context=cs)
- GD: a *small random initialization* makes the network quickly low (stable) rank. This is supported by experiments. — [arXiv](https://arxiv.org/abs/2210.07082?context=cs)
- Limitation: the authors conjecture that some properties, such as the linear decision boundary, may not hold for the non-leaky ReLU. — [arXiv](https://arxiv.org/pdf/2210.07082)
- (†) Near-orthogonality is a condition of the form min_i ‖x_i‖² ≳ C·n·max_{i≠j} |⟨x_i, x_j⟩|. Labels can be arbitrary, including noisy, and the second layer is fixed. — [arXiv](https://arxiv.org/pdf/2210.07082)

**Kou, Chen & Gu (2023). "Implicit Bias of Gradient Descent for Two-layer ReLU and Leaky ReLU Networks on Nearly-orthogonal Data." NeurIPS 2023. arXiv:2310.18935. Authors: Yiwen Kou, Zixiang Chen, Quanquan Gu.**
- Uses gradient descent rather than gradient flow, on nearly orthogonal data.
  - Leaky ReLU: the stable rank of the trained weights **converges to 1**.
  - ReLU: the stable rank stays **bounded by a constant**.
  - In both cases, all training points asymptotically reach the *same normalized margin*. — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/602f5c1b803c53b2aaf0b3864bf3383a-Abstract.html); [arXiv](https://arxiv.org/pdf/2310.18935)
- Motivation: GD (as opposed to GF) implicit-bias theory existed only for *smooth* networks. The authors call theirs the first implicit-bias result for two-layer ReLU networks trained by GD that goes "beyond the KKT point." — [NSF PAR copy](https://par.nsf.gov//servlets/purl/10472631)

**Timor, Vardi & Shamir (2023). "Implicit Regularization Towards Rank Minimization in ReLU Networks." ALT 2023, PMLR 201. arXiv:2201.12760 (Jan 2022). Authors: Nadav Timor, Gal Vardi, Ohad Shamir.**
- Negative: unlike linear networks, "gradient flow on ReLU networks may no longer tend to minimize ranks," even approximately, for "most" datasets of size 2. This is proved and shown empirically. — [arXiv](https://arxiv.org/abs/2201.12760v1); [PMLR](https://proceedings.mlr.press/v201/timor23a.html)
- Positive: "ReLU networks of sufficient depth are provably biased towards low-rank solutions in several reasonable settings." — [arXiv](https://arxiv.org/abs/2201.12760v1)
- (†) The positive results go through the max-margin/KKT characterization for exponential-type losses. — [PMLR PDF](https://proceedings.mlr.press/v201/timor23a/timor23a.pdf)

**Kunin, Yamamura, Ma & Ganguli (2023). "The Asymmetric Maximum Margin Bias of Quasi-Homogeneous Neural Networks." ICLR 2023 (oral). arXiv:2210.03820. Authors: Daniel Kunin, Atsushi Yamamura, Chao Ma, Surya Ganguli.**
- Defines *quasi-homogeneous* models, which cover "nearly all neural networks with homogeneous activations, even those with biases, residual connections, and normalization layers." Studies GF on exponential loss past separability. — [arXiv](https://arxiv.org/abs/2210.03820); [ICLR](https://iclr.cc/virtual/2023/poster/10967)
- The homogeneous max-margin results generalize. However, GF "implicitly favors a subset of the parameters," unlike homogeneous models, where all parameters are treated equally. This asymmetric-norm preference "can degrade robustness." — [arXiv](https://arxiv.org/abs/2210.03820)
- Applied to networks with normalization layers, the theorem gives a mechanism for **Neural Collapse**. — [arXiv](https://arxiv.org/abs/2210.03820)
- (†) Definition: f(e^{αΛ}θ; x) = e^{α} f(θ; x) for a diagonal Λ ⪰ 0. The induced max-margin problem weights parameter groups according to Λ. — [arXiv PDF](https://arxiv.org/pdf/2210.03820)

**Safran, Vardi & Lee (2022). "On the Effective Number of Linear Regions in Shallow Univariate ReLU Networks: Convergence Guarantees and Implicit Bias." NeurIPS 2022. arXiv:2205.09072. Authors: Itay Safran, Gal Vardi, Jason D. Lee.**
- Labels are the sign of a width-r teacher network. GF on a univariate shallow student reaches perfect training accuracy and has O(r) linear regions, which implies a generalization bound. — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d2dc4d6c7b102d05f111c02a32e7c6bc-Abstract.html); [arXiv](https://arxiv.org/abs/2205.09072)
- The authors' slides give the bound as "at most 32r + 67 linear regions." Assumptions: i.i.d. normal initialization, and a compactly supported input distribution with bounded density. Proof idea: too many student pieces inside one teacher piece would violate the KKT conditions of the implicit-bias limit. This uses the Lyu–Li/Ji–Telgarsky characterization *constructively*. — [NeurIPS slides](https://NeurIPS.cc/media/neurips-2022/Slides/54436.pdf)

### Inferences
- **Parameter-space versus function-space margins.** For a two-layer ReLU network Σ_j a_j σ(⟨w_j, x⟩), the rescaling (a_j, w_j) → (c·a_j, w_j/c) leaves the function unchanged. So min ‖θ‖² over representations of a fixed f equals 2 Σ_j |a_j|‖w_j‖, which is the path/variation norm. A KKT point of Lyu–Li's ℓ2 problem (P) is therefore a first-order stationary point of the F1 max-margin problem among width-m networks. This links Lyu & Li to Chizat & Bach. (Standard rescaling argument, my inference.)
- **"GD maximizes the margin" is a first-order statement.** In ReLU networks it means KKT stationarity, not global or even local optimality (Vardi–Shamir–Srebro). The KKT point reached is chosen by initialization scale and early-phase alignment (Lyu et al. 2021; Frei et al. 2023; Kou et al. 2023). Implicit bias in nonlinear networks is therefore a property of the *trajectory*, not only of the loss geometry.
- **The guarantees are asymptotic.** Lyu & Li's rates are logarithmic in t, so practical training stops far from the margin limit. Consequences that assume the limit (KKT-based low rank, KKT-based data reconstruction) describe late-phase behaviour.
- **Regime-specific structure.** On high-dimensional, nearly orthogonal data, leaky-ReLU networks trained to max margin are effectively *linear, rank-1 or rank-2 classifiers*, even with arbitrary label noise. This explains "benign" interpolation and, as Q6 discusses, non-robustness. ReLU (non-leaky) gives only bounded stable rank.
- **Homogeneity is a fragile idealization.** Biases, residual connections and normalization layers make networks quasi-homogeneous, and the bias becomes an asymmetric norm (Kunin et al.). For non-homogeneous networks the normalized margin can even decrease (Vardi et al.). Results for idealized homogeneous networks do not transfer to practical architectures automatically.

### Gaps
- **[UNVERIFIED — recollection]** Nacson, Gunasekar, Lee, Srebro, Soudry, "Lexicographic and Depth-Sensitive Margins in Homogeneous and Non-Homogeneous Deep Models," ICML 2019, arXiv:1905.07325.
- **[UNVERIFIED]** Frei, Vardi, Bartlett, Srebro, "Benign Overfitting in Linear Classifiers and Leaky ReLU Networks from KKT Conditions for Margin Maximization," COLT 2023, arXiv:2303.01462.
- **[UNVERIFIED]** Cai, Zhou, Wu, Mei, Lindsey, Bartlett, "Implicit Bias of Gradient Descent for Non-Homogeneous Deep Networks," ICML 2025, arXiv:2502.16075. 2025 extension of directional convergence and margin results beyond homogeneity.
- **[UNVERIFIED]** Tsilivis, Vardi, Kempe, "Flavors of Margin: Implicit Bias of Steepest Descent in Homogeneous Neural Networks," ICLR 2025, arXiv:2410.22069. Optimizer-dependent margins, e.g., Adam/sign-GD tending toward ℓ∞-type geometry.
- **[UNVERIFIED]** Min, Vidal, Mallada, "Early Neuron Alignment in Two-layer ReLU Networks with Small Initialization," ICLR 2024, arXiv:2307.12851.
- **[UNVERIFIED]** Vardi, "On the Implicit Bias in Deep-Learning Algorithms," Communications of the ACM 2023, arXiv:2208.12591. This is the survey the brief recommends.
- **Discrete-time GD.** Whether finite-step GD on non-smooth ReLU networks inherits the KKT characterization in general is not settled by the sources verified here. Kou et al. 2023 covers two-layer networks on nearly orthogonal data.
- The exact constants and rates marked (†) were not checked against the full text in this session.

---

## Q2. Regression with square loss: impossibility, function-space characterizations, convex duality, small-initialization dynamics, stability and large step sizes

### Takeaway
No explicit function of the parameters can capture the implicit regularization of GF on ReLU networks with square loss (Vardi & Shamir 2021). The literature therefore works in restricted regimes:
1. **Explicit min-norm / weight-decay characterizations in function space.**
   - Univariate: ∫|f''| and linear splines (Savarese et al. 2019).
   - Multivariate: an L1 norm of the Radon transform of a fractional Laplacian (Ongie et al. 2020), with Banach-space representer theorems and ridge splines (Parhi & Nowak 2021, 2022).
   - Exact convex (group-lasso) reformulations (Pilanci & Ergen 2020).
2. **Dynamics-based characterizations.**
   - Kernel versus adaptive regimes give cubic versus linear splines (Williams et al. 2019).
   - Small initialization produces quantization and early alignment (Maennel et al. 2018).
   - On orthogonal inputs, GF goes saddle-to-saddle to a minimal-variation-norm interpolator (Boursier et al. 2022).
   - Early alignment is "two-edged": it can block interpolation (Boursier & Flammarion, JMLR 2025), and above a sample threshold it yields an OLS-like simple solution (Boursier & Flammarion, ICML 2025).
3. **Step-size and stability-based biases.**
   - Linearly stable minima have bounded weighted TV of f' or of the Laplacian (Mulayoff et al. 2021; Nacson et al. 2023).
   - In 1D this gives near-optimal rates (Qiao et al. 2024).
   - In dimension d it gives an exponential curse of dimensionality ("neural shattering", Liang et al. 2025).
   - Large-step SGD noise drives sparse features (Andriushchenko et al. 2023).

### Cited Findings

**Impossibility of an explicit regularizer.**
- **Vardi & Shamir (2021). "Implicit Regularization in ReLU Networks with the Square Loss." COLT 2021, PMLR 134:4224–4258. arXiv:2012.05156.**
  - For a **single ReLU neuron**, it is "impossible to characterize the implicit regularization with the square loss by any explicit function of the model parameters." An approximate characterization is possible. — [PMLR](https://proceedings.mlr.press/v134/vardi21b.html); [arXiv](https://arxiv.org/abs/2012.05156v1)
  - For depth-2 networks, the implicit regularizer likewise cannot be expressed as an explicit function of the parameters, except for the "balancedness" property (Du et al. 2018). — [PMLR](https://proceedings.mlr.press/v134/vardi21b.html)
  - Note: arXiv v1 lists Shamir first; PMLR and arXiv v3 list Vardi first. — [arXiv v1](https://arxiv.org/abs/2012.05156v1)

**Univariate dynamics: kernel versus adaptive regimes.**
- **Williams, Trager, Panozzo, Silva, Zorin & Bruna (2019). "Gradient Dynamics of Shallow Univariate ReLU Networks." NeurIPS 2019. arXiv:1906.07842.**
  - Setting: overparameterized shallow ReLU networks with 1D input, solving least-squares interpolation.
  - Two regimes, "kernel" and "adaptive," determined by the relative initialization scale of the layers and by how initialization coefficients scale with width.
  - Kernel regime: a smooth, curvature-minimizing interpolant, which is a **cubic spline** under uniform initialization.
  - Adaptive regime: a bias toward **linear splines**, with knots clustering at the sample points. — [NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/1f6419b1cbe79c71410cb320fc094775-Abstract.html); [arXiv](https://arxiv.org/pdf/1906.07842)

**Function-space min-norm characterizations (explicit weight decay / min-norm interpolation).**
- **Savarese, Evron, Soudry & Srebro (2019). "How do infinite width bounded norm networks look in function space?" COLT 2019, PMLR 99:2667–2690. arXiv:1902.05040.**
  - For f: ℝ → ℝ represented by an unbounded-width, single-hidden-layer ReLU network, the minimal Euclidean weight norm (the "representation cost") is
    **R(f) = max( ∫|f''(x)| dx , |f'(−∞) + f'(+∞)| )**.
  - Hence the minimal-norm fit to a sample is a **linear spline interpolant**. — [PMLR](https://proceedings.mlr.press/v99/savarese19a.html); [arXiv](https://arxiv.org/pdf/1902.05040)
  - Limitation: univariate only. A later version conjectures a multivariate answer involving the nuclear norm of the Hessian. — [PAR](https://par.nsf.gov/biblio/10107851-how-do-infinite-width-bounded-norm-networks-look-function-space)
- **Ongie, Willett, Soudry & Srebro (2020). "A Function Space View of Bounded Norm Infinite Width ReLU Nets: The Multivariate Case." ICLR 2020. arXiv:1910.01635.**
  - The multivariate representation cost is the L1 norm of the Radon transform of a (d+1)/2-power Laplacian of f (the "R-norm"): ‖f‖_R ∝ ‖𝓡{(−Δ)^{(d+1)/2} f}‖_1, understood in the sense of measures.
  - Functions in the Sobolev space W^{d+1,1} have finite cost.
  - In d > 1, a compactly supported piecewise-linear function has **infinite** cost.
  - **Depth separation in norm:** a 2D function has small norm at depth 3 but cannot be represented by any bounded-norm depth-2 network. — [arXiv](https://arxiv.org/pdf/1910.01635); [ICLR](https://iclr.cc/virtual/2020/poster/1546)
- **Parhi & Nowak (2021). "Banach Space Representer Theorems for Neural Networks and Ridge Splines." JMLR 22(43):1–40. arXiv:2006.05626.**
  - Finite-width single-hidden-layer networks solve continuous-domain linear inverse problems with **total-variation-like regularization in the Radon domain**. The problem is posed over a non-Hilbertian Banach space.
  - The regularizers correspond to **weight decay** and **path-norm** regularization.
  - Introduces *polynomial ridge splines* (truncated-power activations). — [JMLR](https://jmlr.org/papers/v22/20-583.html); [arXiv](https://arxiv.org/pdf/2006.05626)
  - (†) The ReLU seminorm is RTV²(f) = ‖∂_t² Λ^{d−1} 𝓡f‖_𝓜, where Λ is the ramp filter. Sparse solutions exist with no more neurons than data points. — [arXiv](https://arxiv.org/pdf/2006.05626)
- **Parhi & Nowak (2022). "What Kinds of Functions do Deep Neural Networks Learn? Insights from Variational Spline Theory." SIAM J. Mathematics of Data Science 4(2):464–489. arXiv:2105.03361.**
  - A representer theorem for **deep** ReLU networks over compositions of Radon-domain second-order bounded-variation (R-BV²) spaces.
  - The solutions are "deep ridge splines" with **skip connections and rank-bounded weight matrices**, which gives theoretical support for those architectural choices. — [arXiv](https://arxiv.org/abs/2105.03361v3)

**Exact convex reformulation.**
- **Pilanci & Ergen (2020). "Neural Networks are Convex Regularizers: Exact Polynomial-time Convex Optimization Formulations for Two-layer Networks." ICML 2020, PMLR 119:7695–7705. arXiv:2002.10553.**
  - A finite-dimensional, polynomial-size convex program globally solves two-layer ReLU training with weight decay.
  - Weight-decay ReLU networks are equivalent to **block-ℓ1 (group-lasso) penalized convex models**. The derivation uses semi-infinite duality.
  - Certain convolutional linear networks reduce to ℓ1-regularized models in a discrete Fourier feature space. — [arXiv](https://arxiv.org/abs/2002.10553v2); [PMLR](https://proceedings.mlr.press/v119/pilanci20a.html)
  - (†) Form: minimize ‖Σ_j D_j X(v_j − w_j) − y‖²/2 + β Σ_j (‖v_j‖₂ + ‖w_j‖₂) subject to (2D_j − I)X v_j ≥ 0 and (2D_j − I)X w_j ≥ 0. The D_j range over the hyperplane-arrangement activation patterns diag(1[Xu ≥ 0]). Their number is polynomial in n for fixed rank(X). — [arXiv](https://arxiv.org/pdf/2002.10553.pdf)

**Small initialization: quantization, early alignment, saddle-to-saddle.**
- **Maennel, Bousquet & Gelly (2018). "Gradient Descent Quantizes ReLU Network Features." arXiv:1803.08367 (preprint; Google Brain).**
  - With small initialization and learning rate, the weight vectors concentrate on a small number of directions determined by the data.
  - Only finitely many "simple" functions can be produced for a given dataset, regardless of network size. The authors compare this to linear interpolation over a finite set of triangulations.
  - Distribution-independent generalization guarantees do not follow. — [arXiv](https://arxiv.org/abs/1803.08367v1); [Google Research](https://research.google/pubs/gradient-descent-quantizes-relu-network-features/)
- **Boursier, Pillaud-Vivien & Flammarion (2022). "Gradient flow dynamics of shallow ReLU networks for square loss and orthogonal inputs." NeurIPS 2022. arXiv:2206.00939.**
  - Setting: one-hidden-layer ReLU network, square loss, small initialization, **orthogonal inputs**.
  - GF reaches zero training loss despite the nonconvexity, and converges to an interpolator with **minimal variation norm**.
  - The paper gives a quantitative description of the initial alignment and of a saddle-to-saddle dynamic. — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7eeb9af3eb1f48e29c05e8dd3342b286-Abstract-Conference.html); [arXiv HTML](https://arxiv.org/html/2206.00939)
- **Boursier & Flammarion (JMLR 2025; arXiv Jan 2024). "Early alignment in two-layer networks training is a two-edged sword." JMLR 26. arXiv:2401.10791.**
  - A general, quantitative description of the early alignment phase introduced by Maennel et al. (2018). Neurons align with a few key directions, which induces a **sparse representation** tied to the implicit bias at convergence.
  - **Negative:** a simple data example where overparameterized networks fail to reach global minima and get stuck at a spurious stationary point. "Interpolation might not happen at the end of training, even with an infinite number of neurons and infinite training time, for small initialisation scales." — [JMLR](https://jmlr.org/papers/v26/24-1523.html); [arXiv](https://arxiv.org/abs/2401.10791)
- **Boursier & Flammarion (ICML 2025; arXiv Oct 2024). "Simplicity bias and optimization threshold in two-layer ReLU networks." ICML 2025, PMLR 267:5241–5275. arXiv:2410.02348.**
  - Overparameterized two-layer ReLU networks can converge to **simpler, non-interpolating** solutions that improve test loss. The mechanism is early alignment of neurons with directions tied to the ground truth.
  - Informal main result: if **n ≳ d³ log d**, then, regardless of width, the learned function closely approximates the **ordinary least-squares** solution. The authors call this an "optimization threshold." — [PMLR](https://proceedings.mlr.press/v267/boursier25a.html); [arXiv](https://arxiv.org/pdf/2410.02348)

**Minima stability, large step sizes and edge-of-stability effects.**
- **Mulayoff, Michaeli & Soudry (2021). "The Implicit Bias of Minima Stability: A View from Function Space." NeurIPS 2021.** (arXiv ID not verified in this session.)
  - Extends linear-stability theory to non-differentiable minima, which are common in ReLU networks.
  - For univariate single-hidden-layer ReLU networks, SGD is biased toward functions whose **second derivative has a bounded weighted L1 norm**, regardless of initialization. The functions get smoother as the learning rate grows.
  - (†) The bound on ∫|f''(x)| g(x) dx scales like 1/η, with a data-dependent weight g. — [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/944a5ae3483ed5c1e10bbccb7942a279-Abstract.html)
- **Nacson, Mulayoff, Ongie, Michaeli & Soudry (2023). "The Implicit Bias of Minima Stability in Multivariate Shallow ReLU Networks." ICLR 2023. arXiv:2306.17499.**
  - The multivariate analogue: stable minima bound a weighted L1 norm related to the predictor's **Laplacian**, and larger step sizes give smoother predictors.
  - **Depth separation:** a function that stable shallow networks trained with non-vanishing step size cannot approximate, but that a stable two-hidden-layer network realizes.
  - Sobolev-smooth functions can be approximated arbitrarily well by stable shallow networks. — [arXiv](https://arxiv.org/abs/2306.17499); [ICLR](https://www.iclr.cc/virtual/2023/poster/11243)
- **Qiao, Zhang, Singh, Soudry & Wang (NeurIPS 2024, spotlight). "Stable Minima Cannot Overfit in Univariate ReLU Networks: Generalization by Large Step Sizes." arXiv:2406.06838.**
  - For GD with a fixed learning rate, **stable local minima** (not necessarily interpolating) have bounded weighted first-order total variation.
  - This yields a near-optimal MSE rate of **Õ(n^{−4/5})** in the interior of the data support.
  - Simulations show large learning rates produce sparse linear-spline fits. The authors claim the first minima-stability generalization bound in the non-interpolating regime. — [arXiv](https://www.arxiv.org/abs/2406.06838); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ab54dd3cd5e273dbb1e75a5e6203fb42-Abstract.html)
- **Liang, Qiao, Wang & Parhi (NeurIPS 2025; arXiv June 2025). "Stable Minima of ReLU Neural Networks Suffer from the Curse of Dimensionality: The Neural Shattering Phenomenon." arXiv:2506.20779.**
  - For multivariate two-layer overparameterized ReLU networks, flat or stable minima do generalize, but their rates **deteriorate exponentially with the input dimension d**. The upper bound is roughly n^{−1/(2d+4)} up to log factors (v4 PDF).
  - The lower bound uses "neural shattering": flat solutions in which boundary-localized neurons rarely activate but have large weight magnitudes.
  - The result gives an **exponential separation** between flat solutions and low-norm (weight-decay) solutions, which do not suffer the curse. — [arXiv](https://arxiv.org/abs/2506.20779v3); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/118879)
- **Andriushchenko, Varre, Pillaud-Vivien & Flammarion (2023). "SGD with Large Step Sizes Learns Sparse Features." ICML 2023, PMLR 202:903–925. arXiv:2210.05337.**
  - Large step sizes make SGD "bounce" between the walls of the loss valley. Combined with SGD noise, this drives a dynamic that implicitly favors **sparse** predictors ("simple" in the ICML wording).
  - The longer large step sizes keep SGD high in the loss landscape, the stronger the regularization. No explicit regularizer is used. — [PMLR](https://proceedings.mlr.press/v202/andriushchenko23b.html); [arXiv](https://arxiv.org/abs/2210.05337)

**Statistical consequence of min-norm interpolation under noise.**
- **Joshi, Vardi & Srebro (ICLR 2024). "Noisy Interpolation Learning with Shallow Univariate ReLU Networks." arXiv:2307.15396.**
  - For minimum-norm two-layer ReLU interpolators on noisy univariate data, overfitting is **tempered** for L_p losses with p < 2 (including L1) and **catastrophic** for p ≥ 2.
  - It is also catastrophic when taking an expectation over the training set. — [arXiv](https://arxiv.org/abs/2307.15396v3); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/91a23b3e6a2ebaad62e17d0269f88c6b-Abstract-Conference.html)

### Inferences
- **Function-space min-norm results describe explicit regularization.** Savarese, Ongie and Parhi–Nowak characterize weight decay and min-norm interpolation, not GD itself. They describe GD's implicit bias only where GD provably reaches a min-norm interpolator, which is shown for orthogonal inputs with small initialization (Boursier et al. 2022). In general the implicit regularizer is not even expressible (Vardi & Shamir 2021). "Neural networks learn ridge splines" is a statement about regularized ERM, or about the weight-decay limit of training.
- **Three distinct implicit-regularization mechanisms coexist in ReLU regression.** Each induces a different function-space penalty with different statistical consequences:
  - *initialization scale*: kernel/lazy gives an RKHS norm (cubic splines); rich gives variation/R-norm sparsity (linear splines with few knots);
  - *step size / stability*: a **data-weighted** TV bound that weakens where data density is low, hence "neural shattering" near the boundary and a curse of dimensionality;
  - *SGD noise at large step size*: sparse features.
  Low-norm solutions escape the curse of dimensionality, while flat solutions do not (Liang et al. 2025). Flatness and low norm are therefore not interchangeable proxies for "simplicity" in ReLU networks.
- **Implicit bias can override optimization.** With small initialization, early alignment can stop the network from interpolating even at infinite width and infinite time (Boursier & Flammarion 2025). This can be beneficial (an OLS-like solution once n ≳ d³ log d) or harmful (spurious stationary points).
- **Benign overfitting is not generic in ReLU regression.** The min-norm bias gives catastrophic overfitting under squared loss in 1D (Joshi et al. 2024). The classification story (Q1) is more benign.

### Gaps
- **[UNVERIFIED — recollection]** Ergen & Pilanci, "Revealing the Structure of Deep Neural Networks via Convex Duality," ICML 2021, arXiv:2002.09773 (deep extension of convex duality).
- **[UNVERIFIED]** Boursier & Flammarion, "Penalising the biases in norm regularisation enforces sparsity," NeurIPS 2023, arXiv:2303.01353.
- **[UNVERIFIED]** Shevchenko, Kungurtsev, Mondelli, "Mean-field analysis of piecewise linear solutions for wide ReLU networks," JMLR 2022, arXiv:2111.02278.
- **[UNVERIFIED]** Jin & Montúfar, "Implicit bias of gradient descent for mean squared error regression with two-layer wide neural networks," JMLR 2023, arXiv:2006.07356.
- **[UNVERIFIED]** Chen, Kunin, Yamamura, Ganguli, "Stochastic collapse: how gradient noise attracts SGD dynamics towards simpler subnetworks," NeurIPS 2023, arXiv:2306.04251.
- **[UNVERIFIED]** Blanc, Gupta, Valiant, Valiant (COLT 2020), Damian, Ma, Lee (NeurIPS 2021), and Li, Wang, Arora (ICLR 2022) on label-noise and sharpness-reduction biases.
- **[UNVERIFIED]** Zeno, Ongie, Blumenfeld, Weinberger, Soudry, "How do minimum-norm shallow denoisers look in function space?," NeurIPS 2023.
- The arXiv ID for Mulayoff et al. (2021) was not confirmed.
- No verified source specifically analyzes **edge-of-stability** dynamics (sharpness ≈ 2/η oscillation) in ReLU networks beyond the linear-stability results above.

---

## Q3. Depth: bottleneck rank, low-rank simplicity bias, SGD with weight decay, neural collapse

### Takeaway
Depth combined with an ℓ2 penalty (explicit weight decay, or implicit through max-margin) produces a **low-dimensional bottleneck bias**:
- As depth L → ∞, the representation cost of L2-regularized deep networks divided by L converges to a rank-like quantity R^(0)(f), conjectured to be the "bottleneck rank" (Jacot, ICLR 2023).
- Finite-depth corrections trade low dimension against regularity, and hidden layers organize into a bottleneck structure (Jacot, NeurIPS 2023).
- Related results: deeper networks yield lower effective-rank embeddings (Huh et al. 2023); SGD with weight decay provably lowers weight rank (Galanti et al.); sufficiently deep ReLU networks trained to max margin are low-rank (Timor et al. 2023); deep ridge splines have rank-bounded weight matrices (Parhi & Nowak 2022).
- **Neural collapse** (Papyan, Han & Donoho 2020) is the classifier-end case of this geometry. With deep regularization, however, deep neural collapse is *not* optimal, because even lower-rank solutions win (Súkeník et al. 2024). Wide networks trained with weight decay do provably exhibit neural collapse (Jacot et al. 2025).

### Cited Findings

**Jacot (2023a). "Implicit Bias of Large Depth Networks: a Notion of Rank for Nonlinear Functions." ICLR 2023 (top 25%; listed as both oral and poster). arXiv:2209.15055. Author: Arthur Jacot.**
- For fully connected networks with homogeneous nonlinearities, the representation cost of L2-regularized networks converges, as depth → ∞, to a notion of rank over nonlinear functions. — [arXiv](https://arxiv.org/abs/2209.15055v4); [ICLR](https://iclr.cc/virtual/2023/oral/12530)
- At finite depth the paper asks when the global minimum recovers the data's true rank. Very deep networks tend toward **approximately rank-1** solutions, while a range of depths that grows with the number of data points recovers the true rank. — [arXiv](https://arxiv.org/abs/2209.15055v4)
- Applications: the effect of classifier rank on the topology of class boundaries; autoencoders with optimal nonlinear rank act as denoisers. — [arXiv](https://arxiv.org/abs/2209.15055v4)
- (†) Formally, R(f; L) = min{‖θ‖² : f_θ = f}, and lim_{L→∞} R(f; L)/L = R^(0)(f). R^(0) lies between the Jacobian rank and the bottleneck rank (the smallest k such that f = g∘h with h: ℝ^d → ℝ^k), and equality with the bottleneck rank is conjectured. — [arXiv PDF](https://arxiv.org/pdf/2209.15055.pdf)

**Jacot (2023b). "Bottleneck Structure in Learned Features: Low-Dimension vs Regularity Tradeoff." NeurIPS 2023. arXiv:2305.19008.**
- Computes finite-depth corrections, giving a regularity term R^(1) that formalizes a tradeoff between low-dimensional features and smoothness. This lets the network choose the "right" inner dimension. — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4a6695df88f2de0d49f875189ea181ef-Abstract-Conference.html)
- As L → ∞, most hidden representations are approximately R^(0)(f)-dimensional. Most weight matrices have R^(0)(f) singular values near 1, and the rest shrink as O(L^{−1/2}). The arXiv version notes there can be multiple bottlenecks. — [arXiv](https://arxiv.org/pdf/2305.19008)
- Large learning rates are needed to keep the NTK of order L, which gives infinite-depth convergence of the representations. — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4a6695df88f2de0d49f875189ea181ef-Abstract-Conference.html)
- A follow-up on CNNs, "Which Frequencies do CNNs Need? Emergent Bottleneck Structure in Feature Learning" (arXiv:2402.08010), appeared in search results. Only the title and ID were confirmed; authors and venue were not. — [arXiv](https://arxiv.org/pdf/2402.08010)

**Huh, Mobahi, Zhang, Cheung, Agrawal & Isola (2023). "The Low-Rank Simplicity Bias in Deep Networks." TMLR (March 2023). arXiv:2103.10427 (v1 March 2021).**
- Deeper networks are biased toward **lower effective-rank embeddings**. The conjectured reason is that the volume of functions mapping to low-rank embeddings increases with depth.
- In linear networks, the share of low effective-rank solutions grows monotonically with depth. Deeper nonlinear networks learn feature spaces whose kernel has lower rank.
- The bias persists after training and across optimizers. Linear over-parameterization at training time improves image classification, including on ImageNet. — [arXiv](https://arxiv.org/abs/2103.10427); [TMLR (mlanthology)](https://mlanthology.org/tmlr/2023/huh2023tmlr-lowrank)

**Galanti, Siegel, Gupte & Poggio. "SGD and Weight Decay Secretly Minimize the Rank of Your Neural Network." arXiv:2206.05794 (June 2022; v7 Oct 2024). Published as "SGD with Weight Decay Secretly Minimizes the Ranks of Your Neural Networks," Conference on Parsimony and Learning (CPAL) 2025, PMLR 280.**
- Mini-batch SGD with weight decay is biased toward low-rank weight matrices. The effect is stronger with smaller batches, higher learning rates or more weight decay, and weight decay is **necessary** for it.
- The authors report that the link between low rank and test performance is only marginal.
- An earlier title was "SGD and Weight Decay Provably Induce a Low-Rank Bias" (CBMM Memo 140), and a NeurIPS 2024 workshop poster used the original title. — [arXiv](https://arxiv.org/abs/2206.05794v7); [PMLR](https://proceedings.mlr.press/v280/galanti25a.html)

**Depth separations from norm and stability biases (cross-reference to Q2).**
- Some 2D functions have small norm at depth 3 but cannot be represented by any bounded-norm depth-2 ReLU network. — [Ongie et al. 2020](https://arxiv.org/pdf/1910.01635)
- Some functions cannot be approximated by *stable* shallow networks trained with non-vanishing step size, but are realized by stable two-hidden-layer networks. — [Nacson et al. 2023](https://arxiv.org/abs/2306.17499)
- Deep ridge-spline solutions have skip connections and rank-bounded weight matrices. — [Parhi & Nowak 2022](https://arxiv.org/abs/2105.03361v3)
- Sufficiently deep ReLU networks are provably biased toward low-rank solutions. — [Timor et al. 2023](https://arxiv.org/abs/2201.12760v1)

**Neural collapse as an implicit-bias phenomenon.**
- **Papyan, Han & Donoho (2020). "Prevalence of neural collapse during the terminal phase of deep learning training." PNAS 117(40):24652–24663. DOI 10.1073/pnas.2015509117. arXiv:2008.08186.**
  - In the terminal phase of training, which starts when training error first reaches zero and continues while the loss is driven toward zero, four properties appear:
    - (NC1) within-class variability collapses;
    - (NC2) class means form a simplex equiangular tight frame;
    - (NC3) classifiers align with the class means;
    - (NC4) decisions reduce to the nearest class center.
  - The authors claim benefits for generalization, robustness and interpretability. — [arXiv](https://arxiv.org/abs/2008.08186)
- **Mixon, Parshall & Pi (2020). "Neural collapse with unconstrained features." arXiv:2011.11619.**
  - Introduces the **unconstrained features model** (UFM), in which penultimate features are free variables. Neural collapse emerges empirically in the UFM.
  - Points with "strong neural collapse" are a subset of the global minimizers of the empirical risk. — [arXiv](https://arxiv.org/abs/2011.11619v1)
  - A follow-up geometric landscape analysis, "A Geometric Analysis of Neural Collapse with Unconstrained Features" (arXiv:2105.02375), appeared in results; only its title and ID were confirmed. — [arXiv](https://arxiv.org/pdf/2105.02375)
- **Súkeník, Lampert & Mondelli (NeurIPS 2024; arXiv May 2024). "Neural collapse vs. low-rank bias: Is deep neural collapse really optimal?" arXiv:2405.14468.**
  - In the *deep* UFM, deep neural collapse stops being optimal as soon as there are more than two layers or more than two classes.
  - Cause: the **low-rank bias of multi-layer regularization**. The optimal solutions have even lower rank than neural collapse, and gradient descent finds them, both in the model and on real data. — [arXiv](https://arxiv.org/abs/2405.14468); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f9c2ab8d429044e0c35bcece2ff6d123-Abstract.html)
  - A 2025 follow-up, "The Persistence of Neural Collapse Despite Low-Rank Bias" (NeurIPS 2025 poster), extends this to cross-entropy loss. Search summaries report that high-rank structures, including deep neural collapse, are not generally optimal there either. Authors were not confirmed. — [NeurIPS 2025](https://nips.cc/virtual/2025/poster/119425)
- **Jacot, Súkeník, Wang & Mondelli (ICLR 2025, oral; arXiv Oct 2024). "Wide Neural Networks Trained with Weight Decay Provably Exhibit Neural Collapse." arXiv:2410.04887.**
  - Moves beyond the UFM to end-to-end networks that end with at least two linear layers.
  - Generic guarantees:
    - (i) low training error plus balanced linear layers implies within-class variability collapse;
    - (ii) bounded conditioning of the features implies orthogonal class means aligned with the weights.
  - Both hold for networks with a wide first layer, smooth activations and pyramidal topology after gradient training with weight decay. The authors call this the first NC1 guarantee for a deep network trained end-to-end by GD. — [arXiv](https://arxiv.org/abs/2410.04887v1); [ICLR 2025](https://iclr.cc/virtual/2025/oral/31931)
- Kunin et al. (2023) derive a neural-collapse mechanism from the asymmetric max-margin bias of quasi-homogeneous networks with normalization. — [arXiv](https://arxiv.org/abs/2210.03820)

### Inferences
- **One theme, many formalizations.** Depth combined with an ℓ2 penalty, explicit or implicit, makes networks prefer functions that factor through a low-dimensional bottleneck. Different papers formalize this as:
  - Jacot's R^(0) and bottleneck rank (representation cost);
  - Timor's depth-dependent low rank (max-margin/GF);
  - Galanti's SGD-with-weight-decay rank bias (optimizer level);
  - Parhi & Nowak's rank-bounded deep ridge splines (variational);
  - Huh et al.'s effective rank (empirical, volume-based).
  For alignment researchers, this low-dimensional bottleneck is a concrete, mathematically grounded version of "networks compress to a few features."
- **Neural collapse versus low rank.** Neural collapse is the rank-(K−1) simplex case of this bias at the classifier end. Its optimality is regime-dependent: it is optimal for shallow or two-class unconstrained models, but deep regularization prefers *lower* rank (Súkeník et al. 2024). Whether real networks show neural collapse or a lower-rank collapse depends on depth, the loss and the weight-decay strength.
- **Most depth results concern global minima.** They describe representation costs of L2-regularized networks rather than GD dynamics. Dynamics-level guarantees are recent (2024–2025, e.g., Jacot et al. ICLR 2025 for NC1) and need wide first layers and smooth activations, so they do not yet cover plain ReLU.

### Gaps
- **[UNVERIFIED — recollection]** Fang, He, Long, Su, "Exploring deep neural networks via layer-peeled model: Minority collapse in imbalanced training," PNAS 2021, arXiv:2101.12699.
- **[UNVERIFIED]** Han, Papyan, Donoho, "Neural Collapse Under MSE Loss," ICLR 2022, arXiv:2106.02073.
- **[UNVERIFIED]** Súkeník, Mondelli, Lampert, "Deep Neural Collapse Is Provably Optimal for the Deep Unconstrained Features Model," NeurIPS 2023, arXiv:2305.13165.
- **[UNVERIFIED]** Ji, Lu, Zhang, Deng, Su, "An Unconstrained Layer-Peeled Perspective on Neural Collapse," ICLR 2022.
- **[UNVERIFIED]** Le & Jegelka, "Training invariances and the low-rank phenomenon: beyond linear networks," ICLR 2022.
- Authors and venues were not confirmed for arXiv:2105.02375 (Zhu et al.?, likely NeurIPS 2021), arXiv:2402.08010 (Wen & Jacot?), and the NeurIPS 2025 "Persistence of Neural Collapse" paper.
- Whether bottleneck rank equals R^(0) in general was conjectural in Jacot (2023a). Later resolution, if any, was not verified.

---

## Q4. Simplicity and spectral biases, shortcut learning, and grokking as an implicit-bias transition

### Takeaway
Verified empirical and theoretical results show four related behaviours:
- networks fit **low frequencies first** (spectral bias / F-principle; Rahaman et al. 2019; Xu et al. 2020);
- SGD first learns functions **explainable by a linear classifier**, then increasingly complex ones (Kalimeris et al. 2019), with a provable two-layer leaky-ReLU counterpart (Lyu et al. 2021);
- this **simplicity bias can be extreme**, so networks rely solely on the simplest predictive feature, which causes brittleness to distribution shift and adversarial perturbations (Shah et al. 2020);
- small-initialization ReLU dynamics give **few-direction / early-alignment** simplicity (Maennel et al. 2018; Boursier & Flammarion 2025) and depth gives low-rank simplicity (Huh et al. 2023).
The requested Occam / parameter-function-map papers, Boolean leap-complexity / min-degree papers, Morwani et al., Geirhos et al., and all grokking papers **could not be verified** in this session (see Gaps).

### Cited Findings
- **Rahaman, Baratin, Arpit, Draxler, Lin, Hamprecht, Bengio & Courville (2019). "On the Spectral Bias of Neural Networks." ICML 2019 (oral), PMLR 97:5301–5310. arXiv:1806.08734** (first titled "On the Spectral Bias of Deep Neural Networks").
  - Using Fourier analysis, ReLU networks "prioritize learning the low frequency modes" (spectral bias).
  - Lower-frequency components of trained networks are more robust to random parameter perturbations.
  - Learning higher frequencies gets easier as the complexity of the data manifold increases. — [PMLR](https://proceedings.mlr.press/v97/rahaman19a.html); [arXiv](https://arxiv.org/abs/1806.08734v2)
- **Xu, Zhang, Luo, Xiao & Ma (2020). "Frequency Principle: Fourier Analysis Sheds Light on Deep Neural Networks." Communications in Computational Physics 28(5):1746–1767. DOI 10.4208/cicp.OA-2020-0085. arXiv:1901.06523.**
  - Deep networks fit target functions from low to high frequency, shown on MNIST, CIFAR-10 and VGG16. This is the opposite of classical iterative solvers such as Jacobi, which converge faster at high frequencies.
  - The authors attribute it to the regularity of the activation functions. It is offered as an explanation of good generalization on real data and poor generalization on parity or randomized data. — [arXiv](https://arxiv.org/abs/1901.06523v5)
- **Kalimeris, Kaplun, Nakkiran, Edelman, Yang, Barak & Zhang (2019). "SGD on Neural Networks Learns Functions of Increasing Complexity." NeurIPS 2019. arXiv:1905.11604.**
  - Early in training, almost all of the performance gain is explained by a linear classifier. As training proceeds, SGD learns functions of increasing complexity.
  - Measured with a conditional mutual-information metric. Author order and the seventh author's name ("Haofeng Zhang" vs "Fred Zhang") differ between NeurIPS and arXiv. — [NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/b432f34c5a997c8e7c806a895ecc5e25-Abstract.html); [arXiv](https://arxiv.org/abs/1905.11604)
- **Shah, Tamuly, Raghunathan, Jain & Netrapalli (2020). "The Pitfalls of Simplicity Bias in Neural Networks." NeurIPS 2020. arXiv:2006.07710.**
  - Uses piecewise-linear and image-based datasets in which feature "simplicity" is precisely defined.
  - The simplicity bias of SGD and its variants is **extreme**: networks rely exclusively on the simplest predictive feature and stay invariant to complex predictive features.
  - This explains why benign distribution shifts and small adversarial perturbations "significantly degrade model performance." Ensembles and adversarial training can fail to mitigate it. — [arXiv](https://arxiv.org/abs/2006.07710)
  - Reviewer caveats: prior work attributes some of the effect to the cross-entropy loss, and reviewers questioned how well toy-data conclusions transfer to real data. — [NeurIPS 2020 reviews](https://proceedings.neurips.cc/paper/2020/file/6cfe0e6127fa25df2a0ef2ae1067d915-Review.html)
- **Theory for the linear-first phase.** Lyu et al. (2021) prove for two-layer leaky-ReLU networks that GF reaches the global (linear) max-margin solution on symmetric separable data, which supports Kalimeris et al.'s observation theoretically. — [arXiv](https://arxiv.org/abs/2110.13905)
- **Few-direction simplicity at small initialization.**
  - Maennel et al. (2018): weights concentrate on finitely many directions. — [arXiv](https://arxiv.org/abs/1803.08367v1)
  - Boursier & Flammarion (ICML 2025): early alignment gives OLS-like simple solutions for n ≳ d³ log d, regardless of width. — [PMLR](https://proceedings.mlr.press/v267/boursier25a.html)
- **Depth-driven low-rank simplicity.** Huh et al. (2023). — [arXiv](https://arxiv.org/abs/2103.10427)
- **Noise / step-size-driven sparsity.** Andriushchenko et al. (2023). — [PMLR](https://proceedings.mlr.press/v202/andriushchenko23b.html)

### Inferences
- **"Simplicity bias" has at least five distinct operationalizations:**
  1. frequency (spectral bias / F-principle);
  2. linear-first or increasing complexity (Kalimeris; Lyu et al. 2021);
  3. few distinct neuron directions / sparse features (Maennel; Boursier–Flammarion; Andriushchenko);
  4. low rank (Huh; Jacot; Timor);
  5. reliance on a single simple feature (Shah).
  These are not obviously equivalent. A unifying hypothesis, my inference: with small initialization, the early dynamics of ReLU networks are approximately linear or rank-1 (alignment), followed by saddle-to-saddle increases in complexity (Boursier et al. 2022). Spectral bias, linear-first learning and few-direction quantization would all be facets of this incremental-learning picture.
- **Simplicity bias is double-edged.** The same bias that helps generalization (low frequency, linear-first, sparse features) yields shortcut-feature reliance and adversarial brittleness (Shah et al.). This anticipates the generalization-versus-robustness tradeoff in Q6.
- **Grokking as an implicit-bias transition.** Grokking can plausibly be framed as a switch between an early bias (kernel/lazy-like or large-norm) and a late bias (margin/min-norm), consistent with the logarithmic-time margin growth in Q1. The specific papers making this precise could not be verified here (see Gaps).

### Gaps
None of these could be verified in this session (search budget exhausted). Each is **[UNVERIFIED — recollection; verify before citing]**:
- **Parameter-function-map / Occam:**
  - Valle-Pérez, Camargo, Louis, "Deep learning generalizes because the parameter-function map is biased towards simple functions," ICLR 2019, arXiv:1805.08522;
  - Mingard, Valle-Pérez, Skalse, Louis, "Is SGD a Bayesian sampler? Well, almost," JMLR 2021, arXiv:2006.15191;
  - Mingard, Rees, Valle-Pérez, Louis, "Deep neural networks have an inbuilt Occam's razor," Nature Communications 2025, arXiv:2304.06670.
- **Boolean / staircase / min-degree:**
  - Abbe, Boix-Adserà, Misiakiewicz, "The merged-staircase property…," COLT 2022, arXiv:2202.08658;
  - Abbe, Boix-Adserà, Misiakiewicz, "SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics," COLT 2023, arXiv:2302.11055;
  - Abbe, Bengio, Lotfi, Rizk, "Generalization on the Unseen, Logic Reasoning and Degree Curriculum," ICML 2023, arXiv:2301.13105 (the min-degree interpolator bias).
- **Simplicity bias in one hidden layer:** Morwani, Batra, Jain, Netrapalli, "Simplicity Bias in 1-Hidden Layer Neural Networks," NeurIPS 2023, arXiv:2302.00457.
- **Shortcuts:** Geirhos et al., "Shortcut learning in deep neural networks," Nature Machine Intelligence 2020, arXiv:2004.07780.
- **Grokking:**
  - Power et al., "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets," arXiv:2201.02177 (2022);
  - Liu, Michaud, Tegmark, "Omnigrok: Grokking Beyond Algorithmic Data," ICLR 2023, arXiv:2210.01117;
  - Kumar, Bordelon, Gershman, Pehlevan, "Grokking as the transition from lazy to rich training dynamics," ICLR 2024, arXiv:2310.06110;
  - Lyu, Jin, Li, Du, Lee, Hu, "Dichotomy of Early and Late Phase Implicit Biases Can Provably Induce Grokking," ICLR 2024, arXiv:2311.18817;
  - Xu, Wang, Frei, Vardi, Hu, "Benign Overfitting and Grokking in ReLU Networks for XOR Cluster Data," ICLR 2024, arXiv:2310.02541.
- **Other:** Teney et al., "Neural Redshift: Random networks are not random functions," CVPR 2024, arXiv:2403.02241 (simplicity bias at initialization depends on the activation).
- The exact theorem statements of the grokking papers (e.g., which early/late biases and which large-init, small-weight-decay scaling) remain unverified.

---

## Q5. Feature-learning theory as implicit bias: mean-field / muP, rich versus lazy, multi-index models, AGOP

### Takeaway
Among the verified sources, the cleanest statement of "feature learning as implicit bias" is the **rich-regime F1 / variation-norm bias**:
- wide two-layer networks trained in the mean-field regime converge to F1 max-margin, adaptive to hidden low-dimensional structure, while the lazy or output-layer-only regime gives an RKHS (kernel-SVM) solution (Chizat & Bach 2020);
- in regression, the kernel and adaptive regimes give cubic versus linear splines (Williams et al. 2019);
- in the rich regime, neurons quantize or align with few data-determined directions (Maennel et al. 2018; Boursier et al. 2022; Boursier & Flammarion 2025).
The foundational mean-field, muP, multi-index and AGOP papers named in the brief **could not be verified** in this session.

### Cited Findings
- **Rich versus lazy (output-layer-only) bias in classification.**
  - Two-layer, infinite-width networks trained by GF on logistic loss converge to max-margin in a non-Hilbertian (F1) space.
  - Training only the output layer gives a kernel SVM that "lacks this adaptivity." Numerical evidence supports statistical benefits on ReLU networks. — [Chizat & Bach 2020, arXiv](https://arxiv.org/abs/2002.04486); [PMLR](https://proceedings.mlr.press/v125/chizat20a.html)
- **Rich versus lazy in regression.**
  - Initialization scales select a "kernel" regime (smooth, curvature-minimizing, cubic-spline interpolants) or an "adaptive" regime (linear splines with knots at the data). — [Williams et al. 2019](https://proceedings.neurips.cc/paper/2019/hash/1f6419b1cbe79c71410cb320fc094775-Abstract.html)
- **Feature selection through early alignment.**
  - Small initialization concentrates neurons on a few directions. — [Maennel et al. 2018](https://arxiv.org/abs/1803.08367v1)
  - On orthogonal inputs, GF follows a saddle-to-saddle path to the min-variation-norm interpolator. — [Boursier et al. 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7eeb9af3eb1f48e29c05e8dd3342b286-Abstract-Conference.html)
  - Alignment with "a few key directions associated with the ground truth model" gives OLS-like simple solutions when n ≳ d³ log d. — [Boursier & Flammarion 2025, PMLR](https://proceedings.mlr.press/v267/boursier25a.html)
- **Function spaces of the rich regime.** The variation, R-norm and RTV² spaces (Ongie et al. 2020; Parhi & Nowak 2021) are the natural spaces of the rich regime. They are non-Hilbertian and sparsity-promoting, and they include ridge functions f(x) = g(⟨w, x⟩) at a cost independent of the ambient dimension. — [Parhi & Nowak 2021, JMLR](https://jmlr.org/papers/v22/20-583.html); [Ongie et al. 2020](https://arxiv.org/pdf/1910.01635)
- **Feature sparsity from large-step SGD.** — [Andriushchenko et al. 2023](https://proceedings.mlr.press/v202/andriushchenko23b.html)
- **Depth.** Large learning rates are needed to keep the NTK of order L, giving infinite-depth convergence of representations, with bottleneck features. — [Jacot 2023b](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4a6695df88f2de0d49f875189ea181ef-Abstract-Conference.html)

### Inferences
- **Lazy versus rich is an implicit-bias dichotomy.** Lazy/NTK training gives a minimum-RKHS-norm (or kernel max-margin) solution. Rich/mean-field training gives a minimum-F1/variation-norm (or F1 max-margin) solution. The F1 bias is what gives adaptivity to low-dimensional or multi-index structure: a ridge or multi-index target has small F1 norm but can have large RKHS norm in high dimension. This is the conceptual bridge to the unverified multi-index and staircase literature. (My synthesis.)
- **The selected regime is set by parameterization and initialization scale.** Williams et al.'s scales and Chizat & Bach's mean-field scaling show this. muP (Yang & Hu, unverified) is the parameterization that keeps every layer in the rich regime at infinite width. So "which implicit bias" is partly a *design choice* of parameterization rather than a fixed property of the architecture.
- **AGOP / Neural Feature Ansatz (unverified).** This proposal, that first-layer Gram matrices track the average gradient outer product, would be an empirical "feature-level" implicit bias. It is complementary to the low-rank and bottleneck results in Q3 and the alignment results here. Its relationship to them was not checked.

### Gaps
None of the following could be verified (search budget exhausted). Each is **[UNVERIFIED — recollection]**:
- Mei, Montanari, Nguyen, "A mean field view of the landscape of two-layer neural networks," PNAS 2018, arXiv:1804.06561.
- Chizat & Bach, "On the Global Convergence of Gradient Descent for Over-parameterized Models using Optimal Transport," NeurIPS 2018, arXiv:1805.09545.
- Rotskoff & Vanden-Eijnden, arXiv:1805.00915.
- Yang & Hu, "Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks," ICML 2021, arXiv:2011.14522.
- Chizat, Oyallon, Bach, "On Lazy Training in Differentiable Programming," NeurIPS 2019, arXiv:1812.07956.
- Jacot, Gabriel, Hongler, "Neural Tangent Kernel," NeurIPS 2018, arXiv:1806.07572.
- Bach, "Breaking the curse of dimensionality with convex neural networks," JMLR 2017, arXiv:1412.8690 (the F1 space).
- Damian, Lee, Soltanolkotabi, "Neural Networks can Learn Representations with Gradient Descent," COLT 2022, arXiv:2206.15144.
- Abbe, Boix-Adserà, Misiakiewicz, COLT 2022 and COLT 2023 (see Q4).
- Ba et al., "High-dimensional asymptotics of feature learning: how one gradient step improves the representation," NeurIPS 2022, arXiv:2205.01445.
- Ben Arous, Gheissari, Jagannath (information exponent), JMLR 2021, arXiv:2003.10409.
- Radhakrishnan, Beaglehole, Pandit, Belkin, "Mechanism for feature learning in neural networks and backpropagation-free machine learning models," Science 2024, arXiv:2212.13881.
- Kunin et al., "Get rich quick: exact solutions reveal how unbalanced initializations promote rapid feature learning," NeurIPS 2024, arXiv:2406.06158.
- Glasgow, "SGD Finds then Tunes Features in Two-Layer Neural Networks…," ICLR 2024, arXiv:2309.15111.
- 2025–2026 multi-index and AGOP developments were not surveyed, for lack of search budget.

---

## Q6. Robustness, adversarial and privacy consequences of implicit bias

### Takeaway
Verified sources show that implicit biases toward margin, low rank and simplicity carry robustness costs:
- the asymmetric max-margin bias of quasi-homogeneous networks "can degrade robustness" (Kunin et al. 2023);
- extreme simplicity bias explains sensitivity to small adversarial perturbations and benign-looking shifts (Shah et al. 2020);
- on high-dimensional nearly orthogonal data, GF/GD leads to rank ≤ 2 (leaky ReLU), stable rank about 1, linear decision boundaries and equalized normalized margins (Frei et al. 2023; Kou et al. 2023), a geometry that suggests non-robustness.
The papers in the brief that make these tradeoffs and the privacy implications rigorous **could not be verified**: Frei et al. NeurIPS 2023 ("double-edged sword"), Vardi, Yehudai & Shamir NeurIPS 2022, and Haim et al. NeurIPS 2022 on reconstruction.

### Cited Findings
- Quasi-homogeneous networks (with biases, residual connections or normalization) favor a subset of parameters under GF on exponential loss, and "this asymmetric norm preference can degrade robustness." — [Kunin et al. 2023](https://arxiv.org/abs/2210.03820)
- "The extreme nature of SB [simplicity bias] explains why seemingly benign distribution shifts and small adversarial perturbations significantly degrade model performance." Adversarial training and ensembles can fail to mitigate it. — [Shah et al. 2020](https://arxiv.org/abs/2006.07710)
- Leaky-ReLU networks on nearly orthogonal high-dimensional data converge (GF) to networks with rank ≤ 2 and a linear decision boundary. — [Frei et al. ICLR 2023](https://arxiv.org/abs/2210.07082?context=cs)
- GD on such data drives the stable rank to 1 (leaky ReLU) or keeps it bounded (ReLU), with all training points sharing the same normalized margin. — [Kou et al. 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/602f5c1b803c53b2aaf0b3864bf3383a-Abstract.html)
- In univariate regression, flat (stable) minima can exhibit "neural shattering": rarely activating, high-magnitude neurons. This is a structurally pathological solution type that the stability bias permits. — [Liang et al. 2025](https://arxiv.org/abs/2506.20779v3)

### Inferences
- **Why max-margin implies non-robustness here (heuristic, my inference).**
  - Suppose the trained network acts as a near-linear classifier sign(⟨z, x⟩) with z in the span of the training points, and training inputs have norm about √d with near-orthogonal directions.
  - Then a perturbation of size about (margin)/‖z‖ along z flips predictions, which is far smaller than ‖x‖.
  - So the same bias that yields benign overfitting (Q1) yields small-ℓ2-norm adversarial examples.
  - This is the "double-edged sword" the brief attributes to Frei, Vardi, Bartlett & Srebro (NeurIPS 2023), which could not be verified here.
- **Privacy channel (my inference).**
  - At a KKT point of (P), stationarity requires θ = Σ_i λ_i ∇_θ[y_i f(θ; x_i)] with λ_i ≥ 0, and λ_i > 0 only for points on the margin.
  - The trained parameters are therefore an explicit nonnegative combination of per-example gradients at the margin ("support") examples.
  - This is the structural reason implicit bias leaks training data, and it is what KKT-based reconstruction attacks exploit (Haim et al. 2022, unverified).
  - It follows directly from the verified Lyu–Li / Ji–Telgarsky characterization. It is strongest late in training and for small or high-dimensional datasets, where many points are support vectors.
- **Implicit-bias geometry need not oppose robustness.** Which norm is maximized matters: ℓ2 versus asymmetric (Kunin) versus optimizer-dependent (Tsilivis et al., unverified). Changing the activation homogeneity or the optimizer can in principle change the robustness of the selected solution (Min & Vidal 2024, unverified).

### Gaps
All of the following are **[UNVERIFIED — recollection; verify before citing]**:
- Frei, Vardi, Bartlett, Srebro, "The Double-Edged Sword of Implicit Bias: Generalization vs. Robustness in ReLU Networks," NeurIPS 2023, arXiv:2303.01456.
- Vardi, Yehudai, Shamir, "Gradient Methods Provably Converge to Non-Robust Networks," NeurIPS 2022, arXiv:2202.04347.
- Haim, Vardi, Yehudai, Shamir, Irani, "Reconstructing Training Data from Trained Neural Networks," NeurIPS 2022, arXiv:2206.07758.
- Buzaglo et al., "Deconstructing Data Reconstruction: Multiclass, Weight Decay and General Losses," NeurIPS 2023, arXiv:2307.01827.
- Melamed, Yehudai, Vardi, "Adversarial Examples Exist in Two-Layer ReLU Networks for Low Dimensional Linear Subspaces," NeurIPS 2023, arXiv:2303.00783.
- Min & Vidal, "Can Implicit Bias Imply Adversarial Robustness?," ICML 2024, arXiv:2405.15942.
- Smorodinsky, Vardi, Safran, "Provable privacy attacks on trained shallow neural networks," arXiv:2410.07632 (2024).
- Quantitative robustness radii and reconstruction-success conditions therefore cannot be stated from verified sources here.

---

## Synthesis: key insights and open problems

### Takeaway
The implicit bias of ReLU and homogeneous networks is well characterized in a few regimes and provably impossible to summarize with one formula in general:
- **Classification, late phase:** KKT points of ℓ2 margin.
- **Infinite width:** F1 margin or norm.
- **Deep networks with ℓ2:** bottleneck rank.
- **Regression:** step-size stability bounds weighted TV.
- **Small initialization:** early alignment.
What it actually selects depends on the dynamics (initialization scale, step size, noise, depth, homogeneity).

### Key insights for the main body
1. **The canonical classification result is first-order.** GF/GD on separable data with exponential-tailed loss converges in direction to a KKT point of min ‖θ‖² subject to y_i f(θ; x_i) ≥ 1, for L-homogeneous ReLU networks ([Lyu & Li 2020](https://arxiv.org/abs/1906.05890v1); [Ji & Telgarsky 2020](https://arxiv.org/abs/2006.06657v1)). For depth-2 ReLU networks that KKT point need not be even a local max-margin solution ([Vardi, Shamir & Srebro 2022](https://arxiv.org/abs/2110.02732v1)). "Margin maximization" should be stated as stationarity, and convergence is logarithmically slow.
2. **Function-space translation.** In the wide two-layer limit the bias is F1/variation-norm max-margin, not RKHS max-margin. This is the formal content of "feature learning beats kernels" ([Chizat & Bach 2020](https://arxiv.org/abs/2002.04486)). The matching regression geometry is the Radon-domain TV/R-norm with sparse ridge-spline solutions ([Savarese et al. 2019](https://proceedings.mlr.press/v99/savarese19a.html); [Ongie et al. 2020](https://arxiv.org/pdf/1910.01635); [Parhi & Nowak 2021](https://jmlr.org/papers/v22/20-583.html)) and exact group-lasso convex duals ([Pilanci & Ergen 2020](https://proceedings.mlr.press/v119/pilanci20a.html)).
3. **Square loss resists closed-form characterization.** No explicit regularizer R(θ) captures GF's implicit bias even for one ReLU neuron ([Vardi & Shamir 2021](https://proceedings.mlr.press/v134/vardi21b.html)). Positive results are regime-specific: orthogonal inputs with small initialization give min-variation-norm interpolation ([Boursier et al. 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7eeb9af3eb1f48e29c05e8dd3342b286-Abstract-Conference.html)), and initialization scale chooses cubic versus linear splines ([Williams et al. 2019](https://proceedings.neurips.cc/paper/2019/hash/1f6419b1cbe79c71410cb320fc094775-Abstract.html)).
4. **Small-initialization early alignment is the main dynamical mechanism of simplicity in ReLU networks.** Neurons collapse onto a few data-determined directions, giving sparse, low-rank, near-linear solutions ([Maennel et al. 2018](https://arxiv.org/abs/1803.08367v1); [Lyu et al. 2021](https://arxiv.org/abs/2110.13905); [Frei et al. 2023](https://arxiv.org/abs/2210.07082?context=cs); [Kou et al. 2023](https://arxiv.org/pdf/2310.18935)). It is a *two-edged sword*: it can prevent interpolation even at infinite width and time ([Boursier & Flammarion, JMLR 2025](https://jmlr.org/papers/v26/24-1523.html)), or yield OLS-like solutions above n ≳ d³ log d ([Boursier & Flammarion, ICML 2025](https://proceedings.mlr.press/v267/boursier25a.html)).
5. **Step size is an implicit regularizer with its own function-space signature.** Linearly stable minima bound a *data-weighted* TV of f' or of the Laplacian ([Mulayoff et al. 2021](https://proceedings.neurips.cc/paper/2021/hash/944a5ae3483ed5c1e10bbccb7942a279-Abstract.html); [Nacson et al. 2023](https://arxiv.org/abs/2306.17499)). This gives near-optimal Õ(n^{−4/5}) rates in 1D ([Qiao et al. 2024](https://www.arxiv.org/abs/2406.06838)) but an exponential curse of dimensionality in d ("neural shattering", [Liang et al. 2025](https://arxiv.org/abs/2506.20779v3)). Flatness and low norm are **not** interchangeable notions of simplicity.
6. **Depth plus ℓ2 yields a low-dimensional bottleneck bias.** It is formalized as R^(0) / bottleneck rank and bottleneck structure ([Jacot 2023a](https://arxiv.org/abs/2209.15055v4); [Jacot 2023b](https://arxiv.org/pdf/2305.19008)), depth-driven low effective rank ([Huh et al. 2023](https://arxiv.org/abs/2103.10427)), SGD-with-weight-decay rank reduction ([Galanti et al. 2025](https://proceedings.mlr.press/v280/galanti25a.html)), and rank minimization only for sufficiently deep ReLU networks, with shallow counterexamples ([Timor et al. 2023](https://arxiv.org/abs/2201.12760v1)).
7. **Neural collapse is a special case of the bottleneck bias, but not its universal endpoint.** Deep neural collapse is suboptimal beyond two layers or two classes because of the low-rank bias ([Súkeník et al. 2024](https://arxiv.org/abs/2405.14468)). It is provably reached by wide networks trained with weight decay ([Jacot et al. 2025](https://arxiv.org/abs/2410.04887v1)) and mechanistically linked to asymmetric margins with normalization ([Kunin et al. 2023](https://arxiv.org/abs/2210.03820)).
8. **The same biases that explain generalization explain brittleness.** Extreme simplicity bias leads to shortcut reliance and adversarial fragility ([Shah et al. 2020](https://arxiv.org/abs/2006.07710)). Asymmetric margins degrade robustness ([Kunin et al. 2023](https://arxiv.org/abs/2210.03820)). In the KKT characterization, parameters are combinations of support-example gradients, a privacy channel (my inference; the reconstruction papers are unverified). For alignment, implicit bias is a lever that simultaneously shapes generalization, robustness and memorization.
9. **Homogeneity is fragile.** With biases, residual connections or normalization, the bias becomes asymmetric (quasi-homogeneous). For non-homogeneous networks, the normalized margin can decrease ([Kunin et al. 2023](https://arxiv.org/abs/2210.03820); [Vardi et al. 2022](https://arxiv.org/abs/2110.02732v1)). Transfer to practical architectures (transformers, normalization, Adam) needs separate theory.

### Open problems
- **Which KKT point?** We need a characterization of *which* KKT point GF/GD selects for general data in two-layer ReLU networks, beyond nearly orthogonal, symmetric or orthogonal regimes. This is a dynamics-dependent selection rule, given that KKT ≠ local optimum (Vardi et al. 2022).
- **Discrete-time, non-smooth GD.** Extend margin and KKT results to finite-step GD and SGD on non-smooth ReLU networks in general. Kou et al. (2023) handle only two-layer networks on nearly orthogonal data. Also open: quantitative (non-asymptotic) rates at which practical training approaches the margin limit.
- **Square loss beyond special regimes.** The implicit regularizer is not an explicit function of the parameters (Vardi & Shamir 2021). Is there a characterization through the trajectory, or through a function-space functional of (initialization, data)? When does GD reach min-R-norm interpolants in d > 1 with non-orthogonal data?
- **Reconciling the three regression regularizers.** Small-initialization alignment, step-size stability (weighted TV) and SGD-noise sparsity interact in practice. Which dominates, and do practical (large-LR, edge-of-stability) networks escape the curse of dimensionality that stability alone implies (Liang et al. 2025)?
- **Depth: GD versus global minimizers.** Prove that GD (not just L2-regularized global minimizers) on deep ReLU networks reaches bottleneck-rank-minimal solutions. Resolve the R^(0) = bottleneck-rank conjecture. Clarify when neural collapse versus lower-rank collapse occurs in trained networks with non-smooth activations.
- **Unifying simplicity notions.** Is there one framework (e.g., saddle-to-saddle incremental learning) that provably subsumes spectral bias, linear-first learning, low rank, few-direction quantization and minimum-degree bias in ReLU networks? How does each map to shortcut reliance?
- **Robustness-aware implicit bias.** Characterize optimizers, activations or parameterizations whose implicit bias selects robust (large ℓ2 or ℓ∞ input-margin) solutions without sacrificing benign overfitting. Quantify the privacy leakage implied by KKT stationarity as a function of training time, dataset size and dimension.
- **Beyond homogeneity.** Extend the theory to normalization layers, residual streams, attention and adaptive optimizers. The quasi-homogeneous and non-homogeneous results (Kunin 2023; unverified 2025 work by Cai et al. and Tsilivis et al.) are first steps.
