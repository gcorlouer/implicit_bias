# Foundations of Implicit Bias, and Its Theory for Linear Models, Matrix Factorization, Diagonal and Deep Linear Networks (incl. optimizer geometry)

> **Verification legend (read first).** Direct access to arXiv, OpenReview, PMLR, Semantic Scholar and similar sites was blocked in this research environment, and both `curl` and WebFetch were refused. Bibliographic checks therefore relied on web-search result listings only.
> - **[V]**: the title, arXiv ID and venue (where given) were confirmed in search results during this session.
> - **[V-id]**: the arXiv ID and title were confirmed. The venue, and/or the theorem details, come from prior knowledge.
> - **[M]**: the bibliographic details come from prior knowledge and were *not* re-verified here. These are canonical papers whose existence I am highly confident of, but the report writer should spot-check them before final citation.
> - **[S]**: the paper was seen only as a 2025–2026 search-result listing. Its content is known only from snippets, so treat its claims as provisional.
> - Theorem statements marked "(recalled)" are reconstructed from memory of the papers, not from re-reading them. The qualitative claims are reliable, but check constants and exponents against the PDF.

---

## Q1. How is "implicit bias" defined, and what is the taxonomy (optimizer vs parameterization vs inductive bias; parameter vs function space; static vs dynamical; lazy vs rich)?

### Takeaway
"Implicit bias" (or "implicit regularization") means the following. In an underdetermined or over-parameterized problem, the *training procedure itself* (the algorithm, parameterization, initialization and hyperparameters), with no explicit regularizer, selects a particular solution among the many global minimizers. Where possible, it is characterized as the minimizer of some complexity measure subject to fitting the data, or as a KKT point of a margin problem. The field splits along four axes:
1. **Source**: optimizer geometry vs parameterization vs hyperparameters (init scale and shape, step size, noise).
2. **Description**: a static variational characterization ("argmin R s.t. fit") vs a dynamical/trajectory characterization (incremental, saddle-to-saddle).
3. **Space**: parameter space vs function (predictor) space.
4. **Regime**: lazy/kernel (where the bias is an RKHS norm) vs rich/feature-learning (where it is not).

### Cited Findings
- **Origin of the framing.** Neyshabur, Tomioka & Srebro (2014, arXiv 1412.6614; ICLR 2015 workshop) argued that network size is not the operative capacity control in deep learning. Instead, an *implicit* regularization coming from the optimization algorithm (e.g., a norm-based bias) is the "real inductive bias". They drew an analogy to matrix factorization with trace-norm (nuclear-norm) control. [M] — [arXiv:1412.6614](https://arxiv.org/abs/1412.6614)
- Neyshabur et al. (2017, arXiv 1705.03071) "Geometry of optimization and implicit regularization in deep learning" argued that the choice of optimization geometry (e.g., Path-SGD vs SGD) determines which minimizer is found, and hence generalization. [M] — [arXiv:1705.03071](https://arxiv.org/abs/1705.03071)
- Zhang, Bengio, Hardt, Recht & Vinyals (ICLR 2017, arXiv 1611.03530) showed that standard networks fit random labels, so explicit regularization cannot explain generalization. They noted that for linear least squares, SGD from 0 converges to the minimum-ℓ2-norm interpolant, an example of algorithmic implicit regularization. [M] — [arXiv:1611.03530](https://arxiv.org/abs/1611.03530)
- **Survey definition.** Vardi, "On the Implicit Bias in Deep-Learning Algorithms", *Communications of the ACM* 66(6):86–93, June 2023, DOI 10.1145/3571070, arXiv 2208.12591. It frames the generalization puzzle as which of the many zero-training-loss solutions gradient-based training reaches. It states that understanding of implicit bias "has improved dramatically in recent years, but remains far from satisfactory". [V] — [arXiv:2208.12591](https://arxiv.org/pdf/2208.12591); [ACM DL](https://dl.acm.org/doi/10.1145/3571070); [CACM](https://cacm.acm.org/research/on-the-implicit-bias-in-deep-learning-algorithms/)
- **Optimizer geometry as the object of study.** Gunasekar, Lee, Soudry & Srebro (ICML 2018, PMLR 80:1832–1841, oral; arXiv 1802.08246) explicitly pose the question: *can the global minimum reached by an algorithm be characterized by the potential or norm of the algorithm's geometry, independently of hyperparameters such as step size and momentum?* They study mirror descent, natural GD and steepest descent on underdetermined linear regression and separable linear classification, and also cover AdaGrad and matrix factorization. [V] — [arXiv:1802.08246](https://arxiv.org/abs/1802.08246v2); [PMLR](https://proceedings.mlr.press/v80/gunasekar18a.html)
- **Parameterization-induced bias ≈ optimizer-induced bias in function space.** Running GD on a reparameterization w = G(θ) is, in several cases, equivalent to mirror descent on w with a parameterization-dependent potential. Examples:
  - **Diagonal networks.** Woodworth et al. 2020 obtain a "hyperbolic entropy" potential (see Q4).
  - **Shape-dependent potentials.** Azulay et al. 2021 ("Beyond infinitesimal mirror descent") show the potential depends on the initialization shape.
  - **General commuting reparameterizations.** Li, Wang, Lee & Arora (NeurIPS 2022, arXiv 2207.04036, "Implicit bias of gradient descent on reparametrized models: on equivalence to mirror descent") give a general commuting-parameterization condition. [M] — [arXiv:2207.04036](https://arxiv.org/abs/2207.04036)
- **Lazy/kernel regime.** Jacot, Gabriel & Hongler (NeurIPS 2018, arXiv 1806.07572) introduced the Neural Tangent Kernel, Θ(x,x′) = ⟨∇_θ f(x;θ), ∇_θ f(x′;θ)⟩. In the infinite-width NTK parameterization, the NTK is deterministic at init and constant during training, so GF on squared loss equals kernel (ridgeless) regression with the NTK. The implicit bias is then the minimum-RKHS-norm interpolant relative to the initial function. [M] — [arXiv:1806.07572](https://arxiv.org/abs/1806.07572)
- Chizat, Oyallon & Bach (NeurIPS 2019, arXiv 1812.07956, "On lazy training in differentiable programming") showed that laziness comes from *scaling*, not width per se. For a model αh(w) with loss rescaled by 1/α², as α → ∞ the training trajectory tracks that of the linearized model, so the bias is min-distance-from-init in tangent features. They also report that lazy training typically underperforms in practice, e.g., on CNNs. [M] — [arXiv:1812.07956](https://arxiv.org/abs/1812.07956)
- **Kernel vs rich.** Woodworth, Gunasekar, Lee, Moroshko, Savarese, Golan, Soudry & Srebro, "Kernel and Rich Regimes in Overparametrized Models" (COLT 2020, PMLR 125:3635–3673; arXiv 2002.09277, an extension of arXiv 1906.05827). Building on Chizat & Bach, they argue that the *scale of initialization* determines whether a multilayer homogeneous model is in the kernel (lazy) or rich (active) regime, and that this affects generalization. They analyze a depth-D diagonal model exactly and show the transition empirically for matrix factorization and nonlinear networks. [V] — [arXiv:2002.09277](https://arxiv.org/abs/2002.09277v1); [PMLR](https://proceedings.mlr.press/v125/woodworth20a.html); [arXiv:1906.05827](https://arxiv.org/pdf/1906.05827v2.pdf)
- **Initialization *shape* (relative layer scales), not just scale, controls the regime:**
  - Azulay et al. (ICML 2021, arXiv 2102.09769) [M] — [arXiv:2102.09769](https://arxiv.org/abs/2102.09769)
  - Dominé et al. (ICLR 2025, arXiv 2409.14623) give exact solutions for λ-balanced initializations, tracking representations and the NTK from rich to lazy. [V] — [arXiv:2409.14623](https://arxiv.org/abs/2409.14623); [mlanthology ICLR 2025](https://mlanthology.org/iclr/2025/domine2025iclr-lazy/)
  - Kunin et al. (NeurIPS 2024) show that unbalanced layer-specific initialization variances and learning rates set the degree of feature learning. [V] — [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/94074dd5a072d28ff75a76dabed43767-Paper-Conference.pdf)
- **Dynamical/trajectory view (incremental learning).**
  - Saxe, McClelland & Ganguli (ICLR 2014, arXiv 1312.6120) derived exact time-dependent solutions for deep linear nets. They show long plateaus followed by rapid drops, i.e., stage-like learning. [V] — [arXiv:1312.6120](https://arxiv.org/abs/1312.6120)
  - Li, Luo & Lyu (ICLR 2021, arXiv 2012.09839) show that depth-2 matrix factorization with infinitesimal init *is* the Greedy Low-Rank Learning heuristic. [V] — [arXiv:2012.09839](https://arxiv.org/abs/2012.09839)
  - Jacot et al. (arXiv 2106.15933) give a saddle-to-saddle conjecture for DLNs. [V-id] — [arXiv:2106.15933](https://arxiv.org/pdf/2106.15933)
- **The static ("argmin of a norm") view can fail outright.** Razin & Cohen (arXiv 2005.06398) exhibit matrix factorization problems where GD's implicit regularization drives *all norms and quasi-norms to infinity*. They propose rank minimization as the better interpretation. [V-id] — [arXiv:2005.06398](https://arxiv.org/pdf/2005.06398)
- **Stability/flatness-based bias (a third description type).** With finite step size η, only minima with λ_max(∇²L) ≤ 2/η are linearly stable for GD. Mulayoff, Michaeli & Soudry (NeurIPS 2021) turn this into a *function-space* bias for ReLU nets (see Q6). [V] — [NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/file/944a5ae3483ed5c1e10bbccb7942a279-Paper.pdf)
- **Parameter-space vs function-space characterizations: examples.**
  - Lyu & Li (arXiv 1906.05890): KKT points of min ½‖θ‖² s.t. y_i f(θ;x_i) ≥ 1. This is a *parameter-space* margin. [V-id] — [arXiv:1906.05890](https://arxiv.org/pdf/1906.05890)
  - Gunasekar et al. 2018, linear convolutional networks: an ℓ_{2/L} bridge penalty on the DFT of the end-to-end predictor. This is a *function/predictor-space* characterization. [M] — [arXiv:1806.00468](https://arxiv.org/abs/1806.00468)
  - Yun, Krishnan & Mobahi (ICLR 2021, arXiv 2010.02501) give a unifying tensor-based view that subsumes the linear-conv and diagonal results. [V] — [arXiv:2010.02501](https://arxiv.org/pdf/2010.02501)

### Inferences
- **Proposed working taxonomy for the report.** Classify each result by:
  1. **Source**:
     - (a) algorithm geometry: GD, mirror descent (MD), steepest descent, Adam/sign, Muon;
     - (b) parameterization/architecture: depth, diagonal or convolutional structure, homogeneity;
     - (c) hyperparameters: init scale α, init shape/unbalancedness λ or δ, step size η, batch/label noise, weight decay;
     - (d) loss tail: exponential tail → margin; square loss → interpolation, init-dependent.
  2. **Characterization type**:
     - (i) variational/static: argmin R s.t. fit, or the max-margin direction;
     - (ii) dynamical/trajectory: incremental, greedy, saddle-to-saddle;
     - (iii) stability/flatness: which minima are dynamically stable or attractive under finite η or noise.
  3. **Space**: parameter vs function/predictor.
  4. **Regime**: lazy (bias = RKHS/ℓ2 distance from init) vs rich (non-Hilbertian: ℓ1, low rank, bridge quasi-norms).
- **"Implicit bias" vs "inductive bias".** "Implicit bias" is best reserved for the selection among (near-)global minima of the *training* objective that the training procedure induces. "Inductive bias" is the broader set of assumptions, including architecture-as-hypothesis-class and explicit regularizers. Architecture contributes to implicit bias only through how it reshapes the optimization geometry (e.g., depth turns ℓ2 into ℓ_{2/L}).
- Parameterization-induced and optimizer-induced biases are often two views of the same thing. GD on a reparameterization ≈ MD (or a steepest descent with a different geometry) on the predictor. This is why diagonal nets and sign-descent/Adam both yield ℓ1/ℓ∞-flavored biases.

### Gaps
- I could not open Vardi's survey full text (only its front matter and references were returned), so its exact taxonomy headings are not quoted.
- I found no dedicated 2025–2026 *survey* of implicit bias. A search returned only primary papers. One 2025 survey restricted to deep linear networks was found: "Gradient Flow Equations for Deep Linear Neural Networks: A Survey from a Network Perspective" (arXiv 2511.10362). [S] — [arXiv:2511.10362](https://arxiv.org/pdf/2511.10362)
- Telgarsky's deep learning theory lecture notes were not re-checked in this session.

---

## Q2. Linear models: canonical theorems (least squares, separable/non-separable logistic regression, mirror/steepest descent, Adam/sign-GD, AdamW, Muon/spectral descent)

### Takeaway
- **Least squares.** GD/SGD reach the min-‖w−w₀‖₂ interpolant.
- **Mirror descent.** MD with potential ψ reaches the min-Bregman-divergence interpolant, independent of step size.
- **Separable exponential-tailed classification.** GD converges *in direction* to the ℓ2 hard-margin SVM, with ‖w‖ ~ log t and an excruciatingly slow O(1/log t) directional rate. Non-separable data split into a separable subspace (directional, max-margin) and a strongly convex remainder (converges).
- **Changing the geometry changes the margin:**
  - steepest descent w.r.t. ‖·‖ → ‖·‖-max-margin;
  - sign-GD and Adam (with ε → 0) → ℓ∞-max-margin;
  - AdamW → ℓ∞-norm-constrained problem;
  - Spectral descent and Muon → spectral-norm max-margin (multiclass).
- **Regression vs classification.** For *regression*, steepest descent biases are generally *not* norm-characterizable and depend on step size.

### Cited Findings
- **Least squares / min-norm (folklore; restated in Zhang et al. 2017 and Gunasekar et al. 2018).**
  - Setting: L(w) = ‖Xw − y‖², X ∈ ℝ^{n×d}, n < d, with an interpolator existing.
  - Claim: GD with η < 2/λ_max(XᵀX), or SGD, from w₀ stays in w₀ + rowspan(X), so w_∞ = argmin{‖w − w₀‖₂ : Xw = y}.
  - The bias is a property of the *update direction lying in the span of gradients*. [M] — [arXiv:1611.03530](https://arxiv.org/abs/1611.03530); [arXiv:1802.08246](https://arxiv.org/abs/1802.08246v2)
- **Mirror descent (Gunasekar, Lee, Soudry, Srebro, ICML 2018).**
  - Claim: for underdetermined linear regression, MD with a strictly convex potential ψ (∇ψ(w_{t+1}) = ∇ψ(w_t) − η∇L(w_t)) converges to argmin{D_ψ(w, w₀) : Xw = y}. This holds for any step size that ensures convergence, and also with momentum. (recalled)
  - Contrast: for natural GD the characterization is limited to the infinitesimal step-size case. For steepest descent w.r.t. a general norm, the regression limit *depends on the step size* and is not given by the norm. (recalled)
  - Matrix factorization result: a proof bug was fixed in arXiv v2, and the result was reframed as a statement about the factor matrices. [V for paper and its scope; theorem specifics recalled] — [arXiv:1802.08246](https://arxiv.org/abs/1802.08246v2); [PMLR 80](https://proceedings.mlr.press/v80/gunasekar18a.html)
- **Stochastic mirror descent.** Azizan & Hassibi (ICLR 2019, arXiv 1806.00952) independently showed that SMD in the interpolating regime converges to the interpolator closest in Bregman divergence to the init. [M] — [arXiv:1806.00952](https://arxiv.org/abs/1806.00952)
- **Separable logistic regression, Soudry, Hoffer, Nacson, Gunasekar, Srebro, "The Implicit Bias of Gradient Descent on Separable Data" (ICLR 2018; JMLR 19(70), 2018; arXiv 1710.10345, v7 Oct 2024).** [V for paper/venue; statement recalled] — [arXiv:1710.10345](https://arxiv.org/pdf/1710.10345)
  - Assumptions:
    - linearly separable data {(x_i, y_i)};
    - a loss ℓ(u) that is positive, differentiable, monotonically decreasing to 0, β-smooth, with a "tight exponential tail" (logistic and exponential losses qualify);
    - GD with constant step η < 2β⁻¹σ_max⁻²(X), from any initialization.
  - Claim: w(t) = ŵ·log t + ρ(t), where ŵ = argmin‖w‖₂² s.t. y_i wᵀx_i ≥ 1 is the **ℓ2 hard-margin SVM**, and ρ(t) is bounded (for almost all datasets).
  - Rates: ‖w(t)/‖w(t)‖ − ŵ/‖ŵ‖‖ = O(1/log t) (O(log log t/log t) in degenerate cases), the margin gap is O(1/log t), and the loss is O(1/t).
  - Implications: the validation loss can increase while the classifier is still improving. The limit is independent of init and step size. The result extends to multiclass cross-entropy → multiclass SVM.
- **Step-size schedules and faster margin rates.**
  - Nacson, Lee, Gunasekar, Savarese, Srebro, Soudry (AISTATS 2019, arXiv 1803.01905) show that aggressive/normalized step sizes speed margin convergence from logarithmic to polynomial. [M] — [arXiv:1803.01905](https://arxiv.org/abs/1803.01905)
  - Ji & Telgarsky, "Characterizing the implicit bias via a primal-dual analysis" (arXiv 1906.04540; ALT 2021) obtain much faster (≈1/t-type) margin rates with aggressive steps via a primal–dual view. [V-id; rate recalled] — [arXiv:1906.04540](https://arxiv.org/html/1906.04540)
  - Ji, Srebro & Telgarsky (ICML 2021, arXiv 2107.00595) obtain ≈1/t² via dual acceleration. [M] — [arXiv:2107.00595](https://arxiv.org/abs/2107.00595)
- **SGD on separable data.** Nacson, Srebro & Soudry (AISTATS 2019, arXiv 1806.01796) show that SGD with a fixed learning rate also converges in direction to the ℓ2 max-margin. [M] — [arXiv:1806.01796](https://arxiv.org/abs/1806.01796)
- **Non-separable data, Ji & Telgarsky, "The implicit bias of gradient descent on nonseparable data" (COLT 2019; arXiv 1803.07300, originally "Risk and parameter convergence of logistic regression").** [M; search confirmed only that the paper is cited for "general nonseparable data"] — [arXiv:1803.07300](https://arxiv.org/abs/1803.07300)
  - Setting: logistic regression on arbitrary data.
  - Claim (recalled): the data induce a unique decomposition ℝ^d = S ⊕ S^⊥. On S^⊥ the empirical risk is strongly convex with a unique minimizer v̄. On S, the maximal linearly separable subset determines a max-margin direction ū. GD satisfies Π_{S^⊥} w_t → v̄, ‖w_t‖ → ∞, and w_t/‖w_t‖ → ū.
  - Thus the bias = max-margin on the separable part + regularized fit on the rest.
- **GD follows the regularization path.** Ji, Dudík, Schapire & Telgarsky (arXiv 2006.11226; COLT 2020) show that, for general losses with exponential-like tails, the GD limit direction equals that of the norm-constrained regularization path argmin_{‖w‖≤B} L(w) as B → ∞. They also explain how other tails change this. [V-id] — [arXiv:2006.11226](https://arxiv.org/pdf/2006.11226)
- **Steepest descent w.r.t. a general norm (classification).** Gunasekar et al. 2018 show that for separable data with the exponential loss, steepest descent w.r.t. ‖·‖ attains the ‖·‖-max-margin, max_{‖w‖≤1} min_i y_i⟨w, x_i⟩, asymptotically. ℓ1 steepest descent (coordinate descent/boosting) gives the ℓ1 margin. (recalled) [V paper] — [arXiv:1802.08246](https://arxiv.org/abs/1802.08246v2)
- **Mirror flow on separable data.** Pesme, Dragomir & Flammarion (arXiv 2406.12763; NeurIPS 2024): for separable classification, mirror flow converges in direction to a max-margin solution w.r.t. a "horizon" norm/shape determined by the potential's asymptotic behaviour. [V-id; venue/details recalled] — [arXiv:2406.12763](https://arxiv.org/pdf/2406.12763)
  - Sun, Ahn, Thrampoulidis & Azizan (NeurIPS 2022, arXiv 2205.12808) show that p-norm MD maximizes the ℓ_p margin. [M] — [arXiv:2205.12808](https://arxiv.org/abs/2205.12808)
- **AdaGrad.** Qian & Qian (NeurIPS 2019, arXiv 1906.03559) find that on separable data the limit direction is determined by the limiting preconditioner, so it depends on init and hyperparameters and is not a fixed norm. [M] — [arXiv:1906.03559](https://arxiv.org/abs/1906.03559)
- **Adam (with stability constant ε).** Wang, Meng, Chen & Liu (ICML 2021, arXiv 2012.06244) argue that RMSProp/Adam *with* ε still maximize the ℓ2 margin on homogeneous nets, because the preconditioner becomes ε-dominated as gradients vanish. (recalled) [M] — [arXiv:2012.06244](https://arxiv.org/abs/2012.06244)
- **Adam → ℓ∞ margin.** Zhang, Zou & Cao, "The Implicit Bias of Adam on Separable Data" (arXiv 2406.10650; NeurIPS 2024). [V-id; venue M] — [arXiv:2406.10650](https://arxiv.org/abs/2406.10650)
  - Setting: linear logistic regression on separable data, with Adam's stability constant negligible.
  - Claim: Adam converges toward the **maximum ℓ∞-margin** linear classifier (vs ℓ2 for GD). For a general class of diminishing learning rates, convergence occurs in polynomial time, i.e., much faster than GD's 1/log t.
- **AdamW → ℓ∞-constrained optimization.** Xie & Li, "Implicit Bias of AdamW: ℓ∞ Norm Constrained Optimization" (arXiv 2404.04454; ICML 2024).
  - Claim (recalled): if AdamW with weight decay λ converges (under a learning-rate schedule with diverging sum), it converges to a KKT point of min L(x) s.t. ‖x‖_∞ ≤ 1/λ.
  - Mechanism: Adam ≈ normalized steepest descent w.r.t. ℓ∞ (SignGD); decoupled weight decay turns it into a Frank–Wolfe-like constrained method. [V-id via reference list] — cited in [arXiv:2609.33904](https://arxiv.org/pdf/2609.33904)
- **Multiclass, SignGD/Adam/Spectral descent/Muon.** Fan, Schmidt & Thrampoulidis (arXiv 2502.04664; v1 titled "Implicit Bias of SignGD and Adam on Multiclass Separable Data", final title "Implicit Bias of Spectral Descent and Muon on Multiclass Separable Data"; NeurIPS 2025 Spotlight). [V] — [arXiv:2502.04664](https://arxiv.org/abs/2502.04664); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/117324); [v1](https://arxiv.org/pdf/2502.04664v1)
  - Claim: a complete characterization of p-norm normalized steepest descent (NSD) and normalized momentum steepest descent (NMD) for multiclass linear classification with cross-entropy, with rates. Both converge to max-margin solutions w.r.t. the corresponding (entrywise or Schatten) p-norm of the classifier matrix.
  - Spectral descent and Muon → spectral-norm max-margin; SignGD and Adam → max-norm (entrywise ℓ∞) margin.
- **Homogeneous nets.** Tsilivis, Vardi & Kempe, "Flavors of Margin: Implicit Bias of Steepest Descent in Homogeneous Neural Networks" (arXiv 2410.22069; ICLR 2025 [M]). [V-id] — [arXiv:2410.22069](https://arxiv.org/pdf/2410.22069)
  - Claim (recalled): for steepest descent w.r.t. any norm on homogeneous nets, once perfect training accuracy is reached, an algorithm-specific geometric margin increases. Limit points are (generalized) KKT points of margin maximization in that norm.
  - Consequence: Adam/sign-type and GD differ in the margin they maximize even in deep homogeneous nets.
- **2025–2026 refinements of the Adam/Muon picture (provisional).**
  - "Implicit Bias of Per-sample Adam on Separable Data" (arXiv 2510.26303) reports that Adam without the stability constant reaches the ℓ∞-max-margin in full batch, but *loses* this bias under mini-batch/per-sample updates, drifting to data-dependent solutions. [S] — [arXiv:2510.26303](https://www.arxiv.org/pdf/2510.26303v2)
  - Gronich & Vardi, "Watch Your Step: Adam's Margin Maximization Bias" (arXiv 2611.01929, 2026) report that Adam's margin maximization depends on the learning-rate schedule. They also report it fails to maximize any margin in a width-1 linear-network setting. [S] — [arXiv:2611.01929](https://arxiv.org/pdf/2611.01929)
  - "From Spectral to Frobenius: When Muon Loses Its Spectral Implicit Bias" (arXiv 2610.20112, 2026) reports that Muon with *finite* Newton–Schulz iterations selects the Frobenius (not spectral) max-margin direction. [S] — [arXiv:2610.20112](https://arxiv.org/html/2610.20112v1)
  - Further 2026 entries: "On the Two Faces of Adam in Separable Linear Classification" (arXiv 2609.33904) [S]; "Stability Annealing Selects the Implicit Bias of Smoothed Sign Descent" (arXiv 2607.06013) [S]; "The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks" (arXiv 2602.16340) [S]; "Overfitting of Spectral Gradient Descent: How Matrix Geometry shapes Generalization and Implicit Bias" (arXiv 2609.32270) [S]. — [2609.33904](https://arxiv.org/pdf/2609.33904); [2607.06013](https://arxiv.org/pdf/2607.06013); [2602.16340](https://arxiv.org/html/2602.16340); [2609.32270](https://arxiv.org/pdf/2609.32270)
- **Large step sizes (logistic regression).**
  - Wu, Braverman & Lee (NeurIPS 2023, arXiv 2305.11788): GD with *any* constant step size on separable logistic regression still converges in direction to the max-margin, despite non-monotone loss (EoS). [M] — [arXiv:2305.11788](https://arxiv.org/abs/2305.11788)
  - Wu, Bartlett, Telgarsky & Yu (COLT 2024, arXiv 2402.15926): large-step GD with an initial unstable phase can accelerate optimization. [M] — [arXiv:2402.15926](https://arxiv.org/abs/2402.15926)

### Inferences
- **Unifying principle for linear classification.** With exponential-tailed losses, any "normalized steepest descent in geometry ‖·‖" converges to the ‖·‖-max-margin direction:
  - GD → ℓ2;
  - coordinate descent/boosting → ℓ1;
  - sign-GD/Adam(ε → 0) → ℓ∞;
  - Muon/spectral descent → Schatten-∞.
  Decoupled weight decay converts the *margin* bias into an explicit *norm constraint* (AdamW → ℓ∞ ball).
- **Practical caveats.** Optimizer "bias" claims are fragile to implementation details. These include ε in Adam (ε-dominated → ℓ2), batch size (per-sample Adam), lr schedule (Gronich & Vardi), and the number of Newton–Schulz steps in Muon. The idealized geometry is the *ε → 0, full-batch, exact-orthogonalization* limit.
- **Regression vs classification asymmetry.** For square loss, MD biases are clean (Bregman projection), while steepest-descent biases are step-size dependent. For exponential losses, steepest descent biases are clean (margins). Report writers should not transpose results across losses.

### Gaps
- Exact rates in Zhang–Zou–Cao (Adam) and Fan et al. (Muon) were not verified, since the abstracts were only partially surfaced.
- The Ji–Telgarsky nonseparable paper's exact rates and the precise statement of "tight exponential tail" in Soudry et al. were recalled, not re-read.
- Whether Gunasekar et al. 2018 prove *directional* convergence for all norms, or only margin convergence, should be checked. (Recollection: margin convergence, with direction for some cases.)

---

## Q3. Matrix factorization / matrix sensing: nuclear-norm conjecture, deep factorization, "not explainable by norms", greedy low-rank learning, small-init spectral phenomena

### Takeaway
Gunasekar et al. (2017) conjectured that GD on a full-dimensional factorization X = UUᵀ, with infinitesimal init and step size, finds the min-nuclear-norm solution. They proved it only for commuting measurements, and Arora et al. (2019) extended that to any depth. The conjecture fails in general:
- Razin & Cohen (2020) built examples where all norms → ∞ while rank decreases.
- Li, Luo & Lyu (2021) showed that infinitesimal-init GF ≡ Greedy Low-Rank Learning, i.e., a dynamical rank-minimization heuristic.

Modern guarantees (Stöger–Soltanolkotabi 2021; Soltanolkotabi–Stöger–Xie 2023; Chou et al. 2024) explain low-rank recovery via a spectral/alignment phase from small random init, followed by local refinement. The error is controlled by the init scale and is independent of the overparameterization.

### Cited Findings
- **Nuclear-norm conjecture.** Gunasekar, Woodworth, Bhojanapalli, Neyshabur & Srebro, "Implicit Regularization in Matrix Factorization" (NeurIPS 2017; arXiv 1705.09280; ACM DL 10.5555/3295222.3295363). [V] — [arXiv:1705.09280](https://arxiv.org/pdf/1705.09280); [ACM](https://dl.acm.org/doi/pdf/10.5555/3295222.3295363)
  - Setting: symmetric PSD matrix sensing, min_U ‖𝒜(UUᵀ) − y‖² with U ∈ ℝ^{n×n} (full-dimensional, so there is no explicit rank constraint).
  - Conjecture: with small enough step sizes and initialization close enough to the origin, GD converges to the minimum-nuclear-norm solution, argmin{‖X‖_* : 𝒜(X) = y, X ⪰ 0}.
  - Proof scope: proven when the measurement matrices commute. Empirical support otherwise.
- **Deep matrix factorization.** Arora, Cohen, Hu & Luo (NeurIPS 2019; arXiv 1905.13655). [V-id; venue M] — [arXiv:1905.13655](https://arxiv.org/pdf/1905.13655)
  - Model: W = W_N⋯W_1.
  - Commuting case: the theory generalizes to suggest the nuclear norm captures the bias for *arbitrary depth* in this restricted setting.
  - Empirical finding: deep factorizations consistently outperform nuclear-norm minimization at low sample sizes, i.e., they have a stronger low-rank bias with depth.
  - Singular-value dynamics (recalled; under balanced init), with σ_r and (u_r, v_r) the singular values and vectors of W:
    σ̇_r = −N·(σ_r²)^{1−1/N}·⟨∇ℓ(W), u_r v_rᵀ⟩.
    Larger singular values move faster, and more so with depth, which yields incremental rank growth.
  - They suggested norms may not capture the bias at all.
- **Counterexample to norm-based explanations.** Razin & Cohen, "Implicit Regularization in Deep Learning May Not Be Explainable by Norms" (NeurIPS 2020; arXiv 2005.06398). [V-id; venue M] — [arXiv:2005.06398](https://arxiv.org/pdf/2005.06398); [HTML](https://arxiv.org/html/2005.06398)
  - Claim: there exist natural matrix-completion problems on which the implicit regularization (GF on depth ≥ 2 factorizations, small init) drives **all norms and quasi-norms to infinity**. Minimization of *rank* is a more useful interpretation.
  - The analysis supporting the nuclear-norm conjecture is limited to settings that cannot distinguish nuclear-norm minimization from other low-rank-favoring regularizers.
  - Example (recalled): a 2×2 completion problem with observed entries W₁₂ = W₂₁ = 1 and W₂₂ = 0. Every completion has det = −1. GF pushes |W₁₁| → ∞ so that the effective rank → 1.
- **Greedy Low-Rank Learning.** Li, Luo & Lyu, "Towards Resolving the Implicit Bias of Gradient Descent for Matrix Factorization: Greedy Low-Rank Learning" (ICLR 2021; arXiv 2012.09839). [V] — [arXiv:2012.09839](https://arxiv.org/abs/2012.09839); [ICLR 2021](https://iclr.cc/virtual/2021/poster/3291)
  - Claim: for depth-2 matrix factorization, **gradient flow with infinitesimal initialization is mathematically equivalent to Greedy Low-Rank Learning (GLRL)**. GLRL grows a rank-1 component along the top eigenvector of −∇L(0), converges to the rank-1-constrained minimizer, escapes along the next direction, and repeats.
  - Depth ≥ 3: rank minimization becomes likely even at *practical* init scales; depth reduces the need for vanishing init.
  - Consequence (recalled): this yields counterexamples where the infinitesimal-init limit is *not* the min-nuclear-norm solution.
- **Earlier statistical guarantee.** Li, Ma & Zhang (COLT 2018, arXiv 1712.09203): under RIP, GD from small init on an over-parameterized factorization recovers the low-rank PSD ground truth approximately via early dynamics. [M] — [arXiv:1712.09203](https://arxiv.org/abs/1712.09203)
- **Small random init ≈ spectral method.** Stöger & Soltanolkotabi, "Small random initialization is akin to spectral learning: Optimization and generalization guarantees for overparameterized low-rank matrix reconstruction" (NeurIPS 2021; arXiv 2106.15013). [V] — [arXiv:2106.15013](https://arxiv.org/abs/2106.15013); [NeurIPS 2021](https://papers.nips.cc/paper/2021/file/c82836ed448c41094025b4a872c5341e-Paper.pdf)
  - Claim: small random initialization followed by a few iterations of GD behaves like popular spectral methods (a power-method-like alignment with the top eigenspace of 𝒜*𝒜(X*)).
  - Setting (recalled): RIP measurements, symmetric PSD low-rank ground truth, U ∈ ℝ^{n×r′}, any r′ ≥ r.
  - Guarantee (recalled): a local-refinement phase follows, with final error controlled by a power of the init scale and independent of the number of columns r′.
- **Asymmetric case and implicit balancing.** Soltanolkotabi, Stöger & Xie, "Implicit Balancing and Regularization: Generalization and Convergence Guarantees for Overparameterized Asymmetric Matrix Sensing" (COLT 2023, PMLR vol 195; arXiv 2303.14244). They extend the analysis to X = UVᵀ: small random init yields implicit balancing (UᵀU ≈ VᵀV) without an explicit balancing regularizer, plus low-rank recovery. [V] — [arXiv:2303.14244](https://arxiv.org/pdf/2303.14244); [PMLR](https://proceedings.mlr.press/v195/soltanolkotabi23a/soltanolkotabi23a.pdf)
- **Deep matrix factorization, effective rank.** Chou, Gieshoff, Maly & Rauhut, "Gradient Descent for Deep Matrix Factorization: Dynamics and Implicit Bias towards Low Rank" (*Applied and Computational Harmonic Analysis* 68 (2024) 101595; arXiv 2011.13772). [V] — [arXiv:2011.13772](https://arxiv.org/abs/2011.13772); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1063520323000829)
  - Analysis of vanilla GD for deep factorization.
  - The authors locate time intervals where the *effective rank* of the iterates is close to that of a low-rank projection of the ground truth. These intervals give early-stopping criteria.
- **Fine-grained incremental learning.** Jin, Li, Lyu, Du & Lee (ICML 2023, arXiv 2301.11500), "Understanding incremental learning of gradient descent: a fine-grained analysis of matrix sensing", prove the greedy rank-incremental picture for matrix sensing under RIP-type conditions. [M] — [arXiv:2301.11500](https://arxiv.org/abs/2301.11500)
- **Tensor factorization.** Razin, Maman & Cohen (ICML 2021, arXiv 2102.09972): low tensor-rank bias. [M] — [arXiv:2102.09972](https://arxiv.org/abs/2102.09972)
  - Milanesi et al. (arXiv 2105.01346) ask whether deep tensor factorization minimizes a nuclear norm or other measures. [V-id] — [arXiv:2105.01346](https://arxiv.org/pdf/2105.01346)
- **Other 2024–2026 work.**
  - "Compressible Dynamics in Deep Overparameterized Low-Rank Learning & Adaptation" (arXiv 2406.04112, 2024) [S] — [arXiv:2406.04112](https://arxiv.org/html/2406.04112)
  - "Stability of Low-Rank Implicit Regularization in Perturbed Deep Matrix Factorization" (arXiv 2605.28613, 2026) [S] — [arXiv:2605.28613](https://arxiv.org/html/2605.28613)
  - A Morse-theory paper claiming to settle the matrix-factorization conjecture (arXiv 2001.04264) appeared in results. Its claim is unverified beyond the abstract snippet. [S] — [arXiv:2001.04264](https://arxiv.org/pdf/2001.04264)

### Inferences
- **The canonical narrative.**
  1. The nuclear-norm conjecture held in the commuting case, for any depth.
  2. It failed in general, both via norm divergence (Razin–Cohen) and because the dynamics are greedy rank-incremental (Li–Luo–Lyu).
  3. The right object is a *trajectory* (rank-incremental, saddle-to-saddle) rather than a single convex functional.
  4. Finite-sample guarantees come from "spectral initialization emerges from small random init" arguments.
- **Depth trades off against initialization scale.** Deeper factorizations reach low-rank solutions at larger (practical) init, while depth-2 needs vanishing init. This mirrors the diagonal-network picture (Q4).

### Gaps
- The precise Razin–Cohen construction (which entries, which depth) is recalled, not re-read.
- I could not verify whether Li–Luo–Lyu's paper explicitly presents a counterexample to Gunasekar's conjecture. (I recall it does.)
- Sample-complexity exponents in Stöger–Soltanolkotabi were not verified.

---

## Q4. Diagonal linear networks: init scale (ℓ1 ↔ ℓ2), depth, init shape, SGD noise, step size, EoS, saddle-to-saddle, label noise

### Takeaway
Diagonal linear networks (β = u⊙u − v⊙v, or u⊙v, or u^D − v^D) are the cleanest exactly solvable model of the kernel-to-rich transition. With squared loss, GF from init scale α converges to the interpolator minimizing a "hyperbolic entropy" potential Q_α:
- Q_α → ℓ2 as α → ∞ (kernel).
- Q_α → ℓ1 as α → 0 (rich).
- Depth sharpens the transition.

Every algorithmic perturbation studied acts largely by **changing the effective initialization** α → α_∞:
- init shape/unbalancedness;
- SGD noise (shrinks α → sparser);
- large step size (helps SGD, can hurt GD because of non-uniform per-coordinate gain);
- label noise.

Dynamically, vanishing init gives saddle-to-saddle, LARS-like, coordinate-by-coordinate learning.

### Cited Findings
- **Woodworth et al. 2020 (COLT 2020; arXiv 2002.09277).** [V paper; formula recalled] — [arXiv:2002.09277](https://arxiv.org/abs/2002.09277v1); [PMLR](https://proceedings.mlr.press/v125/woodworth20a.html)
  - Setting: depth-2 model f(x) = ⟨w₊² − w₋², x⟩ with w₊(0) = w₋(0) = α·𝟙 (so β₀ = 0), squared loss, gradient flow, an interpolator exists.
  - Claim: β_∞(α) = argmin_β Q_α(β) s.t. Xβ = y, where
    Q_α(β) = α² Σ_i q(β_i/α²), with q(z) = 2 − √(4+z²) + z·arcsinh(z/2).
  - Asymptotics:
    - α → ∞: q(z) ≈ z²/4, so Q_α ∝ ‖β‖₂² (the kernel/NTK min-ℓ2 interpolant).
    - α → 0: Q_α(β) ≈ log(1/α²)·‖β‖₁, so the limit is the min-ℓ1 interpolant (rich regime).
  - Init needed for ℓ1: to be (1+ε)-close to the ℓ1 optimum, α must be extremely small (roughly α ~ exp(−Θ(1/ε)) scale for depth 2).
  - Depth D (β = w₊^D − w₋^D): the analogous potential still interpolates between ℓ2 and ℓ1. For D ≥ 3 the approach to ℓ1 needs only polynomially small α, so depth makes the rich regime reachable at practical scales.
  - The transition also appears empirically in matrix factorization and nonlinear nets.
- **Classification on diagonal/deep linear models: init scale vs training accuracy.** Moroshko, Woodworth, Gunasekar, Lee, Srebro & Soudry (NeurIPS 2020, arXiv 2007.06738).
  - With the exponential loss on separable data, the asymptotic limit (t → ∞) is the ℓ_{2/D}-margin (rich) direction for any α.
  - However, which regime is reached at a *finite* training loss depends jointly on α and the training accuracy. Rich behaviour requires driving the loss to extremely small values when α is moderate. [M] — [arXiv:2007.06738](https://arxiv.org/abs/2007.06738)
- **Initialization shape.** Azulay, Moroshko, Nacson, Woodworth, Srebro, Globerson & Soudry, "On the Implicit Bias of Initialization Shape: Beyond Infinitesimal Mirror Descent" (ICML 2021, arXiv 2102.09769). [M] — [arXiv:2102.09769](https://arxiv.org/abs/2102.09769)
  - Claim (recalled): for β = u⊙v, the per-coordinate conserved quantity δ_i = u_i² − v_i² (relative layer scale) enters the mirror potential along with the overall scale.
    - Balanced, small init (δ → 0, α → 0) → ℓ1-like.
    - Highly unbalanced coordinates behave like a reparameterization-free linear model → ℓ2-like.
  - Thus "shape" matters, not only "scale". The paper also derives non-infinitesimal mirror-descent characterizations, and results for two-layer fully connected nets with a single output.
- **SGD noise helps.** Pesme, Pillaud-Vivien & Flammarion, "Implicit Bias of SGD for Diagonal Linear Networks: a Provable Benefit of Stochasticity" (NeurIPS 2021; arXiv 2106.09524). [V-id; venue M] — [arXiv:2106.09524](https://arxiv.org/pdf/2106.09524)
  - Claim: SGD (stochastic gradient flow model) initialized at α has the implicit bias of GF run from an **effective initialization α_∞**, with α_∞ ⪯ α coordinatewise.
  - Recalled form: the shrinkage factor is exponential in (step size × integrated training loss), so stochasticity yields a sparser (more ℓ1) solution, with a larger benefit for larger step and slower convergence.
  - Note: one 2025 reference list cites the paper as arXiv 2201.02177, which conflicts with the paper's own listing as 2106.09524. Use 2106.09524.
- **Step size changes the bias qualitatively.** Nacson, Ravichandran, Srebro & Soudry, "Implicit Bias of the Step Size in Linear Diagonal Neural Networks" (ICML 2022, PMLR 162:16270–16295). No arXiv version was found. [V] — [PMLR](https://proceedings.mlr.press/v162/nacson22a.html)
  - Claim: the GD step size can have a large qualitative effect on the implicit bias, and hence on generalization.
  - Later summaries (from search, not verified) describe the result as: GD with a large step on a diagonal net with *non-centered* data effectively minimizes ℓ1. Behaviour differs for centered data.
- **Large stepsizes and EoS.** Even, Pesme, Gunasekar & Flammarion, "(S)GD over Diagonal Linear Networks: Implicit Bias, Large Stepsizes and Edge of Stability" (arXiv 2302.08982; NeurIPS 2023 [M]). [V-id] — [arXiv:2302.08982](https://arxiv.org/html/2302.08982)
  - Setting: sparse regression with 2-layer diagonal nets and macroscopic step sizes.
  - Claim: the solution is again a hyperbolic-entropy minimizer with an effective init α_∞.
    - **Large stepsizes consistently benefit SGD for sparse recovery, whereas they can hinder sparse recovery for GD.**
    - Stochasticity leads to a more uniform α_∞ across coordinates. GD's "gain" is shaped by the data covariance diagonal and is non-uniform.
  - The analysis extends into the EoS regime.
- **Saddle-to-saddle.** Pesme & Flammarion, "Saddle-to-Saddle Dynamics in Diagonal Linear Networks" (arXiv 2304.00488; NeurIPS 2023 [M]). [V-id] — [arXiv:2304.00488](https://arxiv.org/pdf/2304.00488)
  - Claim (recalled): for GF with α → 0, after a time rescaling ~ log(1/α), the trajectory converges to a piecewise-constant process jumping between saddles. Each plateau is the minimizer of the loss restricted to a support set, with coordinates activated (or deactivated) one at a time.
  - The jump sequence is computable by an algorithm resembling LARS/homotopy. The final point is the min-ℓ1 interpolator.
- **Incremental learning (related).**
  - Berthier (JMLR 2023, arXiv 2208.14673), "Incremental learning in diagonal linear networks". [M] — [arXiv:2208.14673](https://arxiv.org/abs/2208.14673)
  - Gissin, Shalev-Shwartz & Daniely (ICLR 2020, arXiv 1909.12051), "The implicit bias of depth: how incremental learning drives generalization": depth makes incremental learning sharper. [M] — [arXiv:1909.12051](https://arxiv.org/abs/1909.12051)
- **Statistical optimality.** Vaškevičius, Kanade & Rebeschini (NeurIPS 2019, arXiv 1909.05122): early-stopped GD on the Hadamard parameterization with small init achieves minimax-optimal sparse-recovery rates. [M] — [arXiv:1909.05122](https://arxiv.org/abs/1909.05122)
- **Shape of the noise covariance.** HaoChen, Wei, Lee & Ma, "Shape Matters: Understanding the Implicit Bias of the Noise Covariance" (COLT 2021, arXiv 2006.08680). [M] — [arXiv:2006.08680](https://arxiv.org/abs/2006.08680)
  - Claim (recalled): in an over-parameterized quadratically parameterized linear model, SGD with *label noise* (parameter-dependent noise covariance) recovers the sparse ground truth from arbitrary init. GD with *isotropic Gaussian* parameter noise of comparable scale does not.
  - So the noise covariance shape, not just its magnitude, determines the bias.
- **Reparameterization for constraints.** "Get rid of your constraints and reparametrize: A study in NNLS and implicit bias" (arXiv 2207.08437) and "Linear programming using diagonal linear networks" (arXiv 2310.02535) use diagonal-network implicit bias as an algorithmic tool. [V-id] — [arXiv:2207.08437](https://arxiv.org/pdf/2207.08437); [arXiv:2310.02535](https://arxiv.org/pdf/2310.02535)
  - Chou, Maly & Rauhut, "More is less: inducing sparsity via overparameterization" (arXiv 2112.11027; Information and Inference 2023): deeper Hadamard parameterizations for sparse recovery. [M] — [arXiv:2112.11027](https://arxiv.org/abs/2112.11027)
- **2025–2026.**
  - "Precise Dynamics of Diagonal Linear Networks: A Unifying Analysis by Dynamical Mean-Field Theory" (arXiv 2510.01930, 2025) [S] — [arXiv:2510.01930](https://arxiv.org/pdf/2510.01930)
  - "High-dimensional Limit of SGD for Diagonal Linear Networks" (arXiv 2605.17177, 2026) [S] — [arXiv:2605.17177](https://arxiv.org/pdf/2605.17177)
  - "Implicit Bias of (Stochastic) Gradient Descent on Deep Linear Diagonal Networks" (arXiv 2610.39717, 2026) relates (S)GD on *deep* diagonal nets to *weighted ℓ1* minimization. It gives sufficient conditions on step sizes and quantifies their influence on the bias. [S] — [arXiv:2610.39717](https://arxiv.org/abs/2610.39717)

### Inferences
- **Unified "effective initialization" lens.** For 2-layer diagonal nets, many algorithmic knobs (SGD noise, step size, label noise, init shape) can be summarized as an implicit map α ↦ α_∞ (possibly coordinate-dependent), plugged into the *same* hyperbolic-entropy potential. Sparsity improves when α_∞ is small *and uniform*. This is a powerful expository device for the main body.
- **Why GD and SGD respond differently to large steps.** Large GD steps shrink α non-uniformly, weighted by per-feature curvature, which can bias toward the wrong support. SGD's shrinkage is more uniform.
- **Generality.** Diagonal results are the template for "rich = sparse/low-rank, lazy = ℓ2/RKHS". The same α/δ/depth/η knobs appear in matrix factorization and deep linear nets (Q3, Q5).

### Gaps
- The exact depth-D potential formula and the Azulay et al. shape-dependent potential were not re-verified.
- The precise Nacson et al. 2022 statements (centered vs non-centered data; which direction the step size pushes) could not be read. Only the abstract-level claim is verified.
- HaoChen et al. 2021 bibliographic details were not re-verified in-session.

---

## Q5. Deep linear networks (DLNs): exact dynamics, acceleration/preconditioning, balancedness and conservation laws, alignment and max-margin, linear convnets, unifying view, saddle-to-saddle, Riemannian flows, lazy↔rich exact solutions, unbalanced init, SGD + L2, symmetry and stochastic collapse

### Takeaway
DLNs (f(x) = W_L⋯W_1 x) are where the implicit bias of *depth itself* is cleanest:
- **Conservation laws.** GF conserves W_{k+1}ᵀW_{k+1} − W_kW_kᵀ (balancedness). These laws are complete for linear and ReLU architectures, and they determine the lazy/rich regime via the init shape λ.
- **Dynamics.** With small balanced init, learning is sequential in the singular modes of the input–output correlation (Saxe), i.e., saddle-to-saddle rank growth (Jacot).
- **Function-space dynamics.** Depth acts as a preconditioner that is not a gradient of any regularizer (Arora–Cohen–Hazan), and as a Riemannian flow on fixed-rank manifolds (Bah et al.).
- **Classification.** Fully connected DLNs give ℓ2 max-margin with rank-1 aligned layers, while convolutional/diagonal DLNs give ℓ_{2/L} bridge-penalty margins.
- **Noise.** SGD and noise add rank-reducing biases: absorbing low-rank sets, stochastic collapse to invariant sets.

### Cited Findings
- **Exact dynamics.** Saxe, McClelland & Ganguli, "Exact solutions to the nonlinear dynamics of learning in deep linear neural networks" (arXiv 1312.6120; ICLR 2014). [V] — [arXiv:1312.6120](https://arxiv.org/abs/1312.6120)
  - Verified claims: exact time-dependent solutions; long plateaus followed by rapid transitions; very deep nets incur only a finite, *depth-independent* delay in learning speed when initial weights are in a special class (e.g., greedy pretraining, random orthogonal init), but not with scaled Gaussian init.
  - Recalled statement, two-layer case:
    - Assumptions: whitened inputs Σ_xx = I; input–output correlation Σ_yx = USVᵀ; "decoupled" init aligned with (U, V); small balanced init.
    - Each mode strength a_α obeys τ ȧ = 2a(s_α − a), giving a sigmoid a(t) = s e^{2st/τ}/(e^{2st/τ} − 1 + s/a₀).
    - Learning time ∝ (τ/s) ln(s/a₀): larger singular values are learned first, so stage-like sequential mode learning.
- **Semantic development.** Saxe, McClelland & Ganguli, "A mathematical theory of semantic development in deep neural networks" (PNAS 2019, arXiv 1810.10531): applies the exact dynamics to hierarchical data, so broader distinctions (larger singular values) are learned first, with stage-like transitions. [M] — [arXiv:1810.10531](https://arxiv.org/abs/1810.10531)
- **Discrete GD.** Gidel, Bach & Lacoste-Julien (NeurIPS 2019, arXiv 1904.13262), "Implicit regularization of discrete gradient dynamics in linear neural networks": discrete GD in 2-layer linear nets with small init also learns singular components sequentially. [M] — [arXiv:1904.13262](https://arxiv.org/abs/1904.13262)
- **Implicit acceleration / preconditioning.** Arora, Cohen & Hazan, "On the Optimization of Deep Networks: Implicit Acceleration by Overparameterization" (ICML 2018; arXiv 1802.06509). [V paper; formula recalled] — [arXiv:1802.06509](https://arxiv.org/abs/1802.06509)
  - Verified claim: depth acts as a preconditioner that can accelerate convergence.
  - Recalled statement: under balanced init (W_{j+1}ᵀW_{j+1} = W_jW_jᵀ) and GF, the end-to-end matrix W_e evolves as
    Ẇ_e = −Σ_{j=1}^{N} [W_eW_eᵀ]^{(j−1)/N} ∇L(W_e) [W_eᵀW_e]^{(N−j)/N}.
  - Single-output case: ẇ = −‖w‖^{2−2/N}(∇L(w) + (N−1)·Pr_w[∇L(w)]), an adaptive learning rate + momentum-like term.
  - They prove this update is *not* the gradient flow of any function (so it is not equivalent to any regularizer), and show acceleration on ℓ_p (p > 2) regression.
- **Convergence.** Arora, Cohen, Golowich & Hu (ICLR 2019, arXiv 1810.02281): GD on DLNs converges linearly to a global min under approximately balanced init with a "deficiency margin". [M] — [arXiv:1810.02281](https://arxiv.org/abs/1810.02281)
- **Balancedness.** Du, Hu & Lee, "Algorithmic Regularization in Learning Deep Homogeneous Models: Layers are Automatically Balanced" (NeurIPS 2018, arXiv 1806.00900). [M] — [arXiv:1806.00900](https://arxiv.org/abs/1806.00900)
  - Claim (recalled): for homogeneous activations (linear, ReLU, Leaky ReLU), GF conserves ‖W_{h+1}‖_F² − ‖W_h‖_F² for all h. For linear layers the matrix W_{h+1}ᵀW_{h+1} − W_hW_hᵀ is conserved. GD with small (decaying) steps approximately preserves balancedness.
  - Application: asymmetric matrix factorization from small init converges to a balanced global min.
- **Completeness of conservation laws.** Marcotte, Gribonval & Peyré, "Abide by the Law and Follow the Flow: Conservation Laws for Gradient Flows" (arXiv 2307.00144; NeurIPS 2023 per my recollection — one search snippet said ICML, likely confusing it with the ICML 2024 follow-up). [V-id; venue conflict flagged] — [arXiv:2307.00144](https://arxiv.org/abs/2307.00144)
  - They define and compute the conserved functions of GF (via a Lie-algebra/Jacobian vector-field algorithm).
  - Claim: for a number of ReLU (and linear) architectures, the known laws are recovered and **there are no other independent conservation laws**.
  - Follow-ups:
    - "Keep the Momentum: Conservation Laws beyond Euclidean Gradient Flows" (arXiv 2405.12888): momentum-based flows have time-dependent conservation laws. [V-id] — [arXiv:2405.12888](https://arxiv.org/abs/2405.12888)
    - "Transformative or Conservative? Conservation laws for ResNets and Transformers" (arXiv 2506.06194, 2025). [V-id] — [arXiv:2506.06194](https://arxiv.org/html/2506.06194)
    - "Conservation Laws for Modern Neural Architectures" (arXiv 2606.17816, 2026). [S] — [arXiv:2606.17816](https://arxiv.org/html/2606.17816)
- **Symmetries and broken conservation laws.** Kunin, Sagastuy-Brena, Ganguli, Yamins & Tanaka, "Neural mechanics: symmetry and broken conservation laws in deep learning dynamics" (ICLR 2021, arXiv 2012.04728): finite learning rate, weight decay and momentum break the GF conservation laws in predictable ways. [M] — [arXiv:2012.04728](https://arxiv.org/abs/2012.04728)
- **Layer alignment and max-margin.** Ji & Telgarsky, "Gradient descent aligns the layers of deep linear networks" (ICLR 2019, arXiv 1810.02032). [M] — [arXiv:1810.02032](https://arxiv.org/abs/1810.02032)
  - Setting: linearly separable data, exponential/logistic loss, GF (or GD with small steps), init with risk below a threshold.
  - Claims (recalled):
    1. risk → 0 and ‖W_k‖ → ∞;
    2. each normalized W_k/‖W_k‖_F → a rank-1 matrix u_{k+1}u_kᵀ, and adjacent layers align (|v_{k+1}ᵀ u_k| → 1);
    3. the end-to-end predictor converges in direction to the **ℓ2 max-margin** solution.
- **Directional convergence.** Ji & Telgarsky (NeurIPS 2020, arXiv 2006.06657): directional convergence for definable homogeneous nets. [M] — [arXiv:2006.06657](https://arxiv.org/abs/2006.06657)
  - Lyu & Li (ICLR 2020, arXiv 1906.05890). [V-id] — [arXiv:1906.05890](https://arxiv.org/pdf/1906.05890)
    - Assumptions: L-homogeneous models, exponential/logistic loss, and a time t₀ at which all training points are correctly classified with small enough loss.
    - Claims: the smoothed normalized margin increases, and every limit direction of θ(t)/‖θ(t)‖ is a KKT point of min ½‖θ‖² s.t. y_i f(θ; x_i) ≥ 1.
- **Linear convolutional networks.** Gunasekar, Lee, Soudry & Srebro, "Implicit Bias of Gradient Descent on Linear Convolutional Networks" (NeurIPS 2018, arXiv 1806.00468). [M] — [arXiv:1806.00468](https://arxiv.org/abs/1806.00468)
  - Assumptions: separable data, exponential-type loss; the loss → 0 and the iterates/gradients converge in direction (assumed).
  - Claims:
    - Fully connected L-layer linear nets: the end-to-end predictor → the ℓ2 max-margin direction, *independent of depth*.
    - L-layer linear convolutional nets (full-width circular convolutions): the direction → a first-order stationary point of min ‖ŵ‖_{2/L} s.t. y_n⟨w, x_n⟩ ≥ 1, where ŵ is the DFT of the linear predictor. This is a bridge (quasi-)norm in the Fourier domain, giving frequency-domain sparsity; L = 2 already gives ℓ1 in frequency.
    - Diagonal nets: the ℓ_{2/L} margin in the standard basis.
- **Unifying tensor view.** Yun, Krishnan & Mobahi, "A Unifying View on Implicit Bias in Training Linear Neural Networks" (ICLR 2021; arXiv 2010.02501). [V paper] — [arXiv:2010.02501](https://arxiv.org/pdf/2010.02501)
  - Scope: the implicit bias of GF on linear nets via a *tensor formulation* covering fully connected, diagonal and convolutional (including non-full-width filters) architectures. Results subsume Gunasekar et al.'s linear-conv and diagonal results.
  - Recalled details:
    - Regression: for orthogonally decomposable networks, the limit is an init-dependent interpolant that interpolates between min-ℓ2 and ℓ_{2/L}-type solutions.
    - Classification: the limit direction is a stationary point of an ℓ_{2/L}-margin in a transformed (singular-value) space.
- **Saddle-to-saddle in DLNs.** Jacot, Ged, Şimşek, Hongler & Gabriel, "Saddle-to-Saddle Dynamics in Deep Linear Networks: Small Initialization Training, Symmetry, and Sparsity" (arXiv 2106.15933). [V-id; venue not found] — [arXiv:2106.15933](https://arxiv.org/pdf/2106.15933)
  - Conjecture (supported by experiments, with partial proofs): GF with very small init in DLNs visits a sequence of saddles, i.e., minimizers restricted to rank 0, 1, 2, …, learning the target's singular values in decreasing order.
  - Rigorous part (recalled): the first escape from the origin, along the top singular direction, is proven.
- **Riemannian flows.** Bah, Rauhut, Terstiege & Westdickenberg, "Learning deep linear neural networks: Riemannian gradient flows and convergence to global minimizers" (arXiv 1910.05505; *Information and Inference* 2022 [M]). [V-id] — [arXiv:1910.05505](https://arxiv.org/abs/1910.05505)
  - Claim: under balanced init, the end-to-end matrix's flow is a **Riemannian gradient flow on the manifold of rank-r matrices** (with a depth-dependent metric), and GF converges to a critical point.
  - Recalled: for almost all inits (proved for N = 2 / under conditions), convergence is to a global minimizer of the rank-constrained problem.
- **Lazy → rich exact solutions.** Dominé, Anguita, Proca, Braun, Kunin, Mediano & Saxe, "From Lazy to Rich: Exact Learning Dynamics in Deep Linear Networks" (arXiv 2409.14623; ICLR 2025). [V] — [arXiv:2409.14623](https://arxiv.org/abs/2409.14623); [UCL VoR](https://discovery.ucl.ac.uk/id/eprint/10205845/7/Domine_From%20Lazy%20to%20Rich.%20Exact%20Learning%20Dynamics%20in%20Deep%20Linear%20Networks_VoR.pdf)
  - Claim: exact solutions for **λ-balanced initializations** (W₂ᵀW₂ − W₁W₁ᵀ = λI, the relative scale across layers), tracking how representations and the NTK evolve across the rich (λ ≈ 0, small scale) to lazy (|λ| → ∞) spectrum.
- **Unbalanced init.** Kunin, Raventós, Dominé, Chen, Klindt, Saxe & Ganguli, "Get rich quick: exact solutions reveal how unbalanced initializations promote rapid feature learning" (NeurIPS 2024; arXiv 2406.06158 [M]). [V venue/authors] — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/94074dd5a072d28ff75a76dabed43767-Paper-Conference.pdf)
  - Claim: exact solutions (minimal models with a conserved δ) show how layer-specific init variances and learning rates set the degree of feature learning.
  - **Unbalanced "upstream" initializations, which speed up learning in earlier layers, accelerate rich learning.** Balance is not necessary for richness.
- **Mixed regimes.** Tu, Aranguri & Jacot (NeurIPS 2024, arXiv 2405.17580), "Mixed dynamics in linear networks: unifying the lazy and active regimes". [M] — [arXiv:2405.17580](https://arxiv.org/abs/2405.17580)
- **Role of init.** Min, Tarmoun, Vidal & Mallada (ICML 2021, arXiv 2105.06351): explicit role of initialization (imbalance) on convergence and implicit bias of overparametrized linear nets. [M] — [arXiv:2105.06351](https://arxiv.org/abs/2105.06351)
- **SGD + L2: one-way jumps to low rank.** Wang & Jacot, "Implicit bias of SGD in L2-regularized linear DNNs: One-way jumps from high to low rank" (ICLR 2024; arXiv 2305.16038). [V] — [arXiv:2305.16038](https://arxiv.org/abs/2305.16038); [ICLR slides](https://iclr.cc/media/iclr-2024/Slides/18719.pdf)
  - Setting: DLNs with more than one hidden layer, trained on matrix completion with L2 regularization; the regularized loss has multiple local minima of different ranks.
  - Claim: for small enough ridge parameter and learning rate, the sets B_r of minima of rank ≤ r are **absorbing** for SGD. SGD leaves them with probability 0, while from any starting point there is a non-zero probability of entering them. GD does not make such jumps.
  - They argue the Langevin approximation of SGD is inadequate here.
- **Symmetry-induced structure.** Ziyin, "Symmetry Induces Structure and Constraint of Learning" (arXiv 2309.16932; ICML 2024 per my recollection). [M] — [arXiv:2309.16932](https://arxiv.org/abs/2309.16932)
  - Claim (recalled): mirror-reflection symmetries of the loss (invariance under O = I − 2nnᵀ) imply that the fixed-point subspaces are special. Weight decay or SGD noise makes them attractive, producing sparsity, low rank and homogeneous ensembling.
  - This unifies rescaling, rotation and permutation symmetries.
- **Stochastic collapse.** Chen, Kunin, Yamamura & Ganguli, "Stochastic Collapse: How Gradient Noise Attracts SGD Dynamics Towards Simpler Subnetworks" (NeurIPS 2023; arXiv 2306.04251). [V] — [arXiv:2306.04251](https://arxiv.org/abs/2306.04251v3); [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6e4432b912599d11609b9cdf98c823c5-Abstract.html)
  - Claim: SGD exhibits **stochastic attractivity** toward invariant sets, i.e., parameter subsets unmodified by SGD, such as sparse or low-rank subnetworks (e.g., dead or identical neurons). Increased noise strengthens attractivity, so new attractive invariant sets emerge.
  - Consequence: a mechanistic explanation of why long early phases with large learning rates benefit later generalization.
- **Low-rank simplicity bias.**
  - Huh et al. (TMLR 2023, arXiv 2103.10427), "The low-rank simplicity bias in deep networks": deeper linear(izable) nets find lower effective-rank embeddings. [M] — [arXiv:2103.10427](https://arxiv.org/abs/2103.10427)
  - Jacot (ICLR 2023, arXiv 2209.15055): a rank notion for large-depth nonlinear nets. [M] — [arXiv:2209.15055](https://arxiv.org/abs/2209.15055)
- **2025–2026 DLN-adjacent work.**
  - "Stochastic Gradient Descent in the Saddle-to-Saddle Regime of Deep Linear Networks" (arXiv 2604.06366, 2026; notes that the effect of SGD noise on this regime "remains poorly understood") [S] — [arXiv:2604.06366](https://arxiv.org/html/2604.06366)
  - "Saddle-To-Saddle Dynamics in Deep ReLU Networks: Low-Rank Bias in the First Saddle Escape" (arXiv 2505.21722, 2025) [S] — [arXiv:2505.21722](https://arxiv.org/pdf/2505.21722)
  - "A Theory of Saddle Escape in Deep Nonlinear Networks" (arXiv 2605.01288, 2026) [S] — [arXiv:2605.01288](https://arxiv.org/pdf/2605.01288)
  - "Silent Alignment in Two-Layer Linear Networks: A High-Dimensional Perspective" (arXiv 2610.29864, 2026) [S] — [arXiv:2610.29864](https://arxiv.org/pdf/2610.29864)
  - "On the Cone Effect in the Learning Dynamics" (arXiv 2503.16316, 2025) [S] — [arXiv:2503.16316](https://arxiv.org/pdf/2503.16316)
  - "On the Learning Dynamics of Two-layer Linear Networks with Label Noise SGD" (arXiv 2603.10397, 2026) [S] — [arXiv:2603.10397](https://arxiv.org/pdf/2603.10397)
  - "The Accuracy Well: Nonmonotone Accuracy Dynamics at Vanishing Initialization" (arXiv 2610.20439, 2026) [S] — [arXiv:2610.20439](https://arxiv.org/pdf/2610.20439)
  - DLN survey: arXiv 2511.10362 (2025) [S] — [arXiv:2511.10362](https://arxiv.org/pdf/2511.10362)

### Inferences
- **Three layers of DLN implicit bias:**
  1. **Geometric/static**: ℓ2 max-margin for FC DLNs regardless of depth (classification); ℓ_{2/L} bridge penalties for structured (diagonal/conv) DLNs.
  2. **Dynamical**: sequential singular-mode learning and saddle-to-saddle rank growth (regression/sensing), controlled by α, depth and init shape.
  3. **Stochastic**: rank-reducing attractivity of invariant sets under SGD noise and weight decay.
- **Conservation laws as the organizing principle.** Balancedness (Du–Hu–Lee), shown complete by Marcotte et al., determines the mirror potential (Azulay), the lazy/rich regime (Dominé λ-balanced; Kunin δ), and which modifications (finite η, momentum, weight decay, SGD) break it (Kunin 2021; Chen–Kunin 2023; Wang–Jacot 2024).
- **"Depth = implicit regularizer" is subtle.** For FC DLN classification depth does *not* change the limit (ℓ2 margin). For regression and sensing, depth changes the *dynamics* (sharper incremental learning, larger usable α) more than the static limit. For structured (diagonal/conv) DLNs depth changes the static limit (ℓ_{2/L}).

### Gaps
- Venue and publication status of Jacot et al. 2021 (arXiv 2106.15933) not found; it may remain an arXiv preprint.
- The precise conditions under which the saddle-to-saddle conjecture is now fully proven (2024–2026) were not established. Search found only adjacent 2025–2026 preprints.
- Du–Hu–Lee, Ji–Telgarsky 2019, Saxe 2019 PNAS and Ziyin 2024 bibliographic details are [M].
- I did not verify whether Kunin et al.'s arXiv ID is 2406.06158.

---

## Q6. Optimizer-induced biases beyond the parameterization: implicit gradient regularization, SGD's modified loss, flatness via label noise, the zero-loss manifold SDE, edge of stability, minima stability

### Takeaway
Finite step size and stochasticity add biases that exist even for a fixed parameterization:
- **Backward error analysis.**
  - GD ≈ GF on L + (η/4)‖∇L‖².
  - SGD with random shuffling ≈ GF on L + (η/4m)Σ_k‖∇L̂_k‖², penalizing minibatch-gradient norms.
- **Near a manifold of minimizers.** Label-noise SGD performs a slow Riemannian descent on the sharpness tr∇²L along the manifold, on an η⁻² time scale.
- **Large steps.** Full-batch GD self-stabilizes at sharpness ≈ 2/η (EoS), i.e., it implicitly runs projected GD onto {S(θ) ≤ 2/η}.
- **Minima stability.** In function space this yields smoothness biases, e.g., a bounded weighted TV of f′ for ReLU nets, with smoothness increasing in η regardless of init.

### Cited Findings
- **Implicit gradient regularization (IGR).** Barrett & Dherin, "Implicit Gradient Regularization" (ICLR 2021; arXiv 2009.11162). [V paper; formula recalled] — [arXiv:2009.11162](https://arxiv.org/abs/2009.11162)
  - Backward error analysis shows that GD with step h follows, to O(h²), the GF of the modified loss L̃(θ) = L(θ) + (h/4)‖∇L(θ)‖².
  - This biases GD toward flat minima, with solutions robust to parameter perturbations. (The "flat minima" description is verified; the formula is recalled.)
- **SGD's modified loss.** Smith, Dherin, Barrett & De, "On the Origin of Implicit Regularization in Stochastic Gradient Descent" (ICLR 2021; arXiv 2101.12176). [V paper; formula recalled] — [arXiv:2101.12176](https://arxiv.org/abs/2101.12176)
  - Verified: for SGD with random shuffling, the mean iterate stays close to the path of gradient flow *on a modified loss* when the lr is small but finite, and **the implicit regularizer penalizes the norms of the minibatch gradients**.
  - Recalled form: L_SGD = L + (ε/4m) Σ_{k=0}^{m−1} ‖∇L̂_k‖², where L̂_k are the minibatch losses and m the number of batches per epoch. Equivalently L + (ε/4)‖∇L‖² + (ε/4m) Σ_k ‖∇L̂_k − ∇L‖².
  - The variance term scales with lr/batch-size, which explains the lr/batch-size ratio heuristics.
- **Label-noise SGD, local analysis.** Blanc, Gupta, Valiant & Valiant (COLT 2020, arXiv 1904.09080), "Implicit regularization for deep neural networks driven by an Ornstein–Uhlenbeck like process". [M for bibliographic details; claim corroborated via Li–Wang–Arora's description] — [arXiv:1904.09080](https://arxiv.org/abs/1904.09080); [ICLR 2022 spotlight page of Li et al.](https://iclr.cc/virtual/2022/spotlight/7049)
  - Claim: SGD with label noise near a zero-loss minimizer locally decreases a regularizer, the sharpness tr[∇²L] (equivalently Σ_i‖∇_θ f(x_i)‖² for squared loss at interpolation).
  - This analysis is *local*.
- **Label-noise SGD, global analysis.** Damian, Ma & Lee (NeurIPS 2021, arXiv 2106.06530), "Label noise SGD provably prefers flat global minimizers".
  - Claim (recalled): label-noise SGD converges to an approximate stationary point of L + λ·tr∇²L (with λ ∝ η·σ²), globally and in polynomial time. [M] — [arXiv:2106.06530](https://arxiv.org/abs/2106.06530)
- **What happens after zero loss.** Li, Wang & Arora, "What Happens after SGD Reaches Zero Loss? — A Mathematical Framework" (ICLR 2022 spotlight; arXiv 2110.06914). [V] — [arXiv:2110.06914](https://www.alphaxiv.org/de/abs/2110.06914); [ICLR 2022](https://iclr.cc/virtual/2022/spotlight/7049)
  - Claims: when the loss has a manifold Γ of minimizers, SGD with small η tracks GF until near Γ, where gradient noise prevents further convergence.
  - On time scale η⁻², the limiting dynamics are an SDE on Γ. This is a *global* analysis valid for O(η⁻²) steps, vs Blanc et al.'s local one.
  - For label-noise SGD (recalled), the slow dynamics reduce to a Riemannian gradient flow that decreases tr∇²L on Γ.
  - Locally, normal-space dynamics are OU-like.
- **Edge of stability (phenomenon).** Cohen, Kaur, Li, Kolter & Talwalkar (ICLR 2021, arXiv 2103.00065), "Gradient descent on neural networks typically occurs at the edge of stability". [M] — [arXiv:2103.00065](https://arxiv.org/abs/2103.00065)
  - Claims (recalled):
    1. Full-batch GD shows progressive sharpening until λ_max(∇²L) ≈ 2/η.
    2. It then hovers at or just above 2/η while the loss decreases non-monotonically over long horizons, contradicting the classical descent-lemma picture.
- **Self-stabilization.** Damian, Nichani & Lee, "Self-Stabilization: The Implicit Bias of Gradient Descent at the Edge of Stability" (ICLR 2023; arXiv 2209.15594; an earlier version appeared at the NeurIPS 2022 OPT workshop). [V] — [arXiv:2209.15594](https://arxiv.org/abs/2209.15594); [ICLR 2023](https://iclr.cc/virtual/2023/poster/11425)
  - Claim: the dynamics are captured by a cubic Taylor expansion, giving a self-correcting feedback in which instability along the top eigenvector reduces sharpness via the third-order term.
  - Consequence: **GD at EoS implicitly follows projected gradient descent under the constraint S(θ) ≤ 2/η**, where S = λ_max(∇²L).
  - Assumptions (recalled): progressive sharpening and certain alignment/non-degeneracy conditions.
- **Other EoS theory.**
  - Arora, Li & Panigrahi (ICML 2022, arXiv 2205.09745), "Understanding gradient descent on edge of stability in deep learning": sharpness-reduction flow for normalized losses. [M] — [arXiv:2205.09745](https://arxiv.org/abs/2205.09745)
  - Andriushchenko, Varre, Pillaud-Vivien & Flammarion (ICML 2023, arXiv 2210.05337), "SGD with large step sizes learns sparse features". [M] — [arXiv:2210.05337](https://arxiv.org/abs/2210.05337)
- **Minima stability → function space.** Mulayoff, Michaeli & Soudry, "The Implicit Bias of Minima Stability: A View from Function Space" (NeurIPS 2021; pp. 17749–17761 of the NeurIPS'21 proceedings in ACM DL). No arXiv ID was found. [V] — [NeurIPS PDF](https://proceedings.neurips.cc/paper/2021/file/944a5ae3483ed5c1e10bbccb7942a279-Paper.pdf); [NeurIPS poster](https://neurips.cc/virtual/2021/poster/27732); [ACM DL](https://dl.acm.org/doi/10.5555/3540261.3541619)
  - Claims: SGD/GD can stably converge only to minima sufficiently flat w.r.t. the step size (linear stability: λ_max ≤ 2/η). They extend stability analysis to non-differentiable minima, which are common in ReLU nets.
  - For single-hidden-layer univariate ReLU nets, stable solutions have **a bounded weighted L1 norm of the second derivative f″**, regardless of initialization, and the learned function gets smoother as the learning rate increases.
  - Recalled bound: ∫|f″(x)| g(x) dx ≤ 1/η − 1/2, with g a data-dependent weight.
  - Follow-up: Nacson, Mulayoff, Ongie, Michaeli & Soudry, "The Implicit Bias of Minima Stability in Multivariate Shallow ReLU Networks" (arXiv 2306.17499; ICLR 2023 [M]). [V-id] — [ar5iv:2306.17499](https://ar5iv.labs.arxiv.org/html/2306.17499)
  - Related: "Exact Mean Square Linear Stability Analysis for SGD" (arXiv 2306.07850) [V-id] — [arXiv:2306.07850](https://arxiv.org/pdf/2306.07850); "The Implicit Regularization of Dynamical Stability in Stochastic Gradient Descent" (arXiv 2305.17490) [V-id] — [arXiv:2305.17490](https://arxiv.org/pdf/2305.17490)
- **Gradient regularization.** Karakida et al.-style analysis (arXiv 2210.02720, "Understanding Gradient Regularization in Deep Learning: Efficient Finite-Difference Computation and Implicit Bias") connects explicit gradient regularization with IGR and with diagonal-network biases. [V-id; author list not verified] — [arXiv:2210.02720](https://arxiv.org/pdf/2210.02720)
  - "Estimating Implicit Regularization in Deep Learning" (arXiv 2605.05436, 2026) [S] — [arXiv:2605.05436](https://arxiv.org/pdf/2605.05436)

### Inferences
- **Two distinct mechanisms, often conflated:**
  - **Drift/modified-loss biases** (IGR, the SGD modified loss, label-noise sharpness descent): explicit-looking regularizers that act along the trajectory or along the minimizer manifold.
  - **Stability-selection biases** (EoS, minima stability): the step size restricts which minima are reachable at all (λ_max ≤ 2/η), irrespective of any drift.
- **In the diagonal/DLN settings these reduce to the "effective initialization" or "rank-absorbing set" pictures of Q4–Q5.** For example, in Even et al. 2023 large steps change α_∞, and in Wang–Jacot 2024 SGD noise makes low-rank sets absorbing. The report should present them as the same phenomenon viewed in different coordinates.
- **Sharpness-based biases are not reparameterization-invariant.** They are therefore not intrinsically "function-space" biases. Mulayoff et al. show how to translate them into function space for specific architectures.

### Gaps
- Blanc et al., Damian–Ma–Lee and Cohen et al. bibliographic details are [M]. The search confirmed the Blanc result only indirectly, via Li–Wang–Arora.
- Exact constants in IGR and the SGD modified loss were recalled, not re-read.
- No unified theorem connecting EoS self-stabilization to the parameterization biases of DLNs was found, beyond the diagonal-network case (Even et al. 2023).

---

## Q7. Known counterexamples, limitations, and open problems

### Takeaway
The clean "algorithm X on model Y converges to argmin R" picture breaks in several documented ways:
- **No norm suffices** (matrix factorization; ReLU with square loss).
- **Limits don't commute** (α → 0 vs t → ∞; η → 0 vs finite η), and asymptotic margin results may need impractically small loss.
- **KKT ≠ global max-margin.**
- **Geometry-based optimizer biases are fragile** to ε, batch size, schedule and approximation (Newton–Schulz).
- **Regression vs classification** results do not transfer.

### Cited Findings
- **No norm explains matrix factorization.** Razin & Cohen 2020: all norms and quasi-norms → ∞ on natural completion problems. [V-id] — [arXiv:2005.06398](https://arxiv.org/pdf/2005.06398)
  - Li–Luo–Lyu 2021: infinitesimal-init GF ≡ greedy low-rank learning, not a convex-norm minimizer. [V] — [arXiv:2012.09839](https://arxiv.org/abs/2012.09839)
- **No regularizer explains ReLU with square loss.** Vardi & Shamir, "Implicit Regularization in ReLU Networks with the Square Loss" (arXiv 2012.05156; COLT 2021 [M]).
  - Claim (recalled): even for a single ReLU neuron, the implicit regularization of GF cannot be expressed as any explicit function of the parameters. For one-hidden-layer nets, the same holds for a broad class of regularizers. [V-id] — [arXiv:2012.05156](https://arxiv.org/pdf/2012.05156)
- **Steepest descent in regression is step-size dependent.** Its implicit bias is not characterized by the norm, unlike MD (Gunasekar et al. 2018). [V paper; detail recalled] — [arXiv:1802.08246](https://arxiv.org/abs/1802.08246v2)
- **Depth-preconditioning is not a regularizer.** The end-to-end DLN update is provably not the gradient of any function (Arora–Cohen–Hazan 2018). [V paper; detail recalled] — [arXiv:1802.06509](https://arxiv.org/abs/1802.06509)
- **Init-scale dependence and finite vs infinitesimal init.**
  - Depth-2 ℓ1 bias needs exponentially small α (Woodworth et al. 2020). [V paper] — [PMLR](https://proceedings.mlr.press/v125/woodworth20a.html)
  - Classification "rich" margins appear only at very small training loss for moderate α (Moroshko et al. 2020). [M] — [arXiv:2007.06738](https://arxiv.org/abs/2007.06738)
  - Shape matters beyond the infinitesimal mirror-descent picture (Azulay et al. 2021). [M] — [arXiv:2102.09769](https://arxiv.org/abs/2102.09769)
- **KKT vs global optimality.** Lyu & Li and Ji & Telgarsky guarantee only KKT points of the margin problem.
  - Vardi, Shamir & Srebro (NeurIPS 2022, arXiv 2110.02732), "On margin maximization in linear and ReLU networks": in some depth-2 linear/ReLU settings, the KKT point reached is not even a local optimum of the max-margin problem. [M] — [arXiv:2110.02732](https://arxiv.org/abs/2110.02732)
- **Optimizer fragility.**
  - Per-sample/mini-batch Adam loses the ℓ∞ bias (arXiv 2510.26303). [S] — [arXiv:2510.26303](https://www.arxiv.org/pdf/2510.26303v2)
  - Adam's margin depends on the lr schedule (arXiv 2611.01929). [S] — [arXiv:2611.01929](https://arxiv.org/pdf/2611.01929)
  - Muon with finite Newton–Schulz iterations → Frobenius margin (arXiv 2610.20112). [S] — [arXiv:2610.20112](https://arxiv.org/html/2610.20112v1)
  - ε-dominated Adam behaves like GD, i.e., an ℓ2 margin (Wang et al. 2021). [M] — [arXiv:2012.06244](https://arxiv.org/abs/2012.06244)
- **GD vs SGD with large steps.** Large steps hinder sparse recovery for GD but help SGD (Even et al. 2023). [V-id] — [arXiv:2302.08982](https://arxiv.org/html/2302.08982)
- **Langevin/SDE approximations can be wrong.** Wang & Jacot (2024) state that the Langevin approximation of SGD is inadequate for the one-way rank jumps. [V] — [arXiv:2305.16038](https://arxiv.org/abs/2305.16038)
  - HaoChen et al. (2021) show isotropic noise ≠ label noise. [M] — [arXiv:2006.08680](https://arxiv.org/abs/2006.08680)
- **2025–2026 extensions beyond linear models.**
  - Non-homogeneous deep nets: directional convergence and KKT of a margin problem (arXiv 2502.16075; ICML 2025 per search). [V-id] — [arXiv:2502.16075](https://arxiv.org/pdf/2502.16075)
  - "Feature averaging" as an implicit bias of GD causing non-robustness (arXiv 2410.10322; ICLR 2025 per search). [V-id] — [arXiv:2410.10322](https://arxiv.org/abs/2410.10322)
  - Implicit bias (margin maximization) proposed as the origin of neural scaling laws in learning curves (arXiv 2505.13230; ICLR 2026 per search). [V-id] — [arXiv:2505.13230](https://arxiv.org/pdf/2505.13230)
  - Implicit bias in state-space models (arXiv 2611.10237, 2026). [S] — [arXiv:2611.10237](https://arxiv.org/pdf/2611.10237)

### Inferences
- **Directions for the report.** The negative results push the field toward:
  - (i) trajectory-level descriptions (greedy, saddle-to-saddle);
  - (ii) rank or other non-convex complexity measures;
  - (iii) explicit accounting of hyperparameters (α, δ/λ, η, B, ε) as part of the "algorithm".
- **For alignment-oriented readers.** Which of many training-consistent solutions is selected (sparse/low-rank/max-margin in a specific geometry) is determined by choices that are often treated as incidental: init scale and shape, optimizer, ε, batch size, schedule. Out-of-distribution behaviour of interpolating models therefore depends on them. This is an inference, not a claim from a cited paper.

### Gaps
- I could not confirm a complete 2024–2026 proof of the DLN saddle-to-saddle conjecture for generic init.
- I found no consolidated 2025–2026 survey that lists open problems authoritatively. The open problems below are synthesized from the papers above.

---

## Key insights for the main body

1. **Definition to adopt.** Implicit bias is *the selection rule among global minimizers induced by the full training procedure*: optimizer geometry, parameterization, initialization scale and shape, step size, noise and loss tail. When it admits a variational form, it reads "argmin R(·) s.t. fit" (regression) or "‖·‖-max-margin direction" (exponential-tailed classification). When it does not (matrix factorization), it must be described dynamically. (Vardi 2023 CACM; Gunasekar et al. 2018; Razin & Cohen 2020.)
2. **Linear models are fully understood and are the template.**
   - GD/SGD → min-ℓ2 interpolant (square loss).
   - MD → min-Bregman interpolant.
   - GD on separable logistic → ℓ2-SVM direction at rate O(1/log t), with ‖w‖ ~ log t (Soudry et al. 2018). Non-separable → max-margin on the separable subspace plus a convergent strongly convex part (Ji & Telgarsky 2019).
3. **The optimizer's geometry picks the margin.** Normalized steepest descent in norm ‖·‖ → ‖·‖-max-margin:
   - sign-GD/Adam(ε → 0) → ℓ∞ (Zhang–Zou–Cao 2024);
   - AdamW → ℓ∞-ball-constrained KKT (Xie & Li 2024);
   - Spectral descent/Muon → spectral-norm margin (Fan et al. 2025);
   - generalizes to homogeneous nets as KKT points (Tsilivis et al. 2024/25).
   These biases are fragile to ε, batching, schedule and approximate orthogonalization (2025–2026 preprints).
4. **Parameterization ≈ geometry.** GD on u⊙u − v⊙v is mirror descent with a hyperbolic-entropy potential. Init scale α interpolates ℓ2 (lazy) ↔ ℓ1 (rich), init shape/unbalancedness can push back toward ℓ2, and depth makes ℓ1 attainable at polynomially (not exponentially) small α (Woodworth et al. 2020; Azulay et al. 2021). Lazy/NTK = large-α/large-|λ| end of the same continuum (Chizat et al. 2019; Dominé et al. 2025).
5. **Matrix factorization: low rank, not low norm.** The nuclear-norm conjecture holds only for commuting measurements (any depth). In general GF with infinitesimal init = Greedy Low-Rank Learning, and norms can diverge (Gunasekar 2017; Arora 2019; Razin–Cohen 2020; Li–Luo–Lyu 2021). Finite-sample guarantees come from "small random init ≈ spectral initialization" (Stöger–Soltanolkotabi 2021; Soltanolkotabi–Stöger–Xie 2023).
6. **DLNs: conservation laws organize everything.**
   - The balancedness W_{k+1}ᵀW_{k+1} − W_kW_kᵀ is conserved, and these laws are complete for linear/ReLU architectures (Du–Hu–Lee 2018; Marcotte et al. 2023).
   - It sets the regime (λ-balanced exact solutions; unbalanced "upstream" init accelerates rich learning; Kunin et al. 2024).
   - Small init gives sequential singular-mode learning (Saxe 2014) and saddle-to-saddle rank growth (Jacot 2021).
   - Depth acts as a non-gradient preconditioner (Arora–Cohen–Hazan 2018). Classification gives ℓ2 margin with rank-1 aligned layers (Ji–Telgarsky 2019); conv/diagonal structure gives an ℓ_{2/L} bridge penalty (Gunasekar 2018; Yun et al. 2021).
7. **Hyperparameters often act as an "effective initialization".**
   - In diagonal nets, SGD noise, large steps and label noise shrink and reshape α → α_∞. Uniform shrinkage (SGD) helps sparsity; non-uniform shrinkage (large-step GD) can hurt (Pesme et al. 2021; Even et al. 2023).
   - In DLNs, SGD noise with L2 makes low-rank sets absorbing (Wang–Jacot 2024), and noise attracts dynamics to invariant simpler subnetworks (Chen–Kunin et al. 2023).
8. **Step-size and noise biases come in two kinds:**
   - drift-type modified losses: L + (η/4)‖∇L‖² (Barrett–Dherin 2021); minibatch-gradient-norm penalties (Smith et al. 2021); tr∇²L descent on the zero-loss manifold (Blanc 2020; Damian 2021; Li–Wang–Arora 2022);
   - stability selection: EoS self-stabilization ≈ projected GD onto S ≤ 2/η (Cohen 2021; Damian–Nichani–Lee 2023); minima stability ⇒ bounded weighted TV(f′), smoother with larger η (Mulayoff et al. 2021).
9. **Asymptotic characterizations can be practically irrelevant.**
   - ℓ1/rich biases may require exponentially small init (depth 2).
   - Margin biases may require exponentially small loss (Moroshko 2020).
   - Only KKT (not global) optimality is guaranteed for nonlinear/homogeneous nets.
   - Order of limits (α → 0, t → ∞, η → 0) matters.

## Open problems

1. **A rank-type or trajectory-type characterization for general matrix sensing/completion at finite init and finite step.**
   - Precisely when does GD's output equal a greedy-rank (GLRL) solution vs a nuclear-norm solution for depth ≥ 3 with non-commuting measurements?
   - Is there any variational characterization in "rank-like" quasi-norms (cf. Razin–Cohen; Li–Luo–Lyu)?
2. **A full proof of the DLN saddle-to-saddle conjecture** (Jacot et al. 2021) for generic (non-aligned) small init and depth L ≥ 3, including timescales. Also its extension under SGD noise: arXiv 2604.06366 (2026) states that SGD's effect there remains poorly understood.
3. **Joint (α, δ/λ, η, B, label-noise) phase diagram** for DLNs and matrix factorization. This should extend the diagonal-network "effective initialization" calculus (Pesme 2021; Even 2023) and the exact λ-balanced solutions (Dominé 2025; Kunin 2024) to deep, non-diagonal, finite-step SGD.
4. **Edge of stability × parameterization.**
   - What is the implicit bias of GD at EoS for DLNs and matrix factorization (beyond diagonal nets and logistic regression)?
   - Does self-stabilization's "PGD onto S ≤ 2/η" compose with balancedness and rank biases?
5. **Adaptive and geometry-aware optimizers in deep (non-linear, non-homogeneous) models.**
   - Characterize Adam (with realistic ε, β₂, schedules, mini-batches) and Muon (finite Newton–Schulz, with weight decay) beyond linear and homogeneous settings.
   - Reconcile conflicting 2025–2026 findings: ℓ∞ vs schedule-dependent vs data-dependent mini-batch biases; spectral vs Frobenius for Muon.
6. **Global vs KKT margin optimality.** When are KKT points reached by GD on homogeneous nets actually (local or global) max-margin solutions? How should "margin flavors" be compared across optimizers for generalization (Tsilivis et al.; Vardi–Shamir–Srebro 2022)?
7. **Non-asymptotic and finite-loss implicit bias.** Develop rates and finite-time statements that matter at practical training lengths and losses, in light of the 1/log t rates and Moroshko et al.'s accuracy-vs-scale tradeoff.
8. **Function-space descriptions for nonlinear nets.** Given Vardi–Shamir's impossibility result for parameter-space regularizers under square loss, for which architectures and optimizers do function-space characterizations exist? Minima-stability TV-type results suggest some do.
9. **Reparameterization invariance.** Sharpness-based biases (IGR, label noise, EoS) depend on parameterization. An intrinsic, function-space formulation of "flatness bias" for DLNs and factorization models remains open.
10. **Beyond conservation laws.** Marcotte et al. show completeness for GF on linear/ReLU nets. The open question is how the *broken* laws under momentum, weight decay, finite η and SGD quantitatively determine the final bias (Kunin et al. 2021; "Keep the Momentum" 2024; Ziyin 2024).
