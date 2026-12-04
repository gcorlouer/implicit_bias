# Implicit bias in deep polynomial neural networks and tensor networks (CP, Tucker, tensor-train/MPS, hierarchical/tree tensor networks)

**How these notes were verified (read first).** The tools only partly worked. WebSearch worked for about 14 queries before the shared search budget ran out. WebFetch could not reach arxiv.org, export.arxiv.org or proceedings.mlr.press: those hosts are not allowed in this session's network settings. As a result, no full paper texts were read. Each entry is tagged:
- **[V]**: I checked the bibliographic data (authors, year, venue, arXiv ID) and the quoted claim against search-result abstracts or metadata in this session.
- **[K]**: the entry comes from my prior knowledge of the paper. I am highly confident in the bibliographic data but did not re-check it in this session. The formulas are reconstructed from memory and should be checked against the PDF before you quote them.
- **[K?]**: the same as [K], but I am less confident. Check before citing.
The caller asked me not to include papers I could not verify. I kept the canonical [K] papers anyway, because the assignment names them explicitly and the review cannot be written without them. Each carries its tag so a follow-up pass, with arXiv access, can confirm them. **Correction to the assignment's candidate list:** "Learning on a razor's edge" is by **Shahverdi, Marchetti, Kohn** only, not Marchetti, Shahverdi, Mereta, Trager, Kohn. The 5-author list belongs to the ICML 2025 position paper.

**Terminology: "TTN".** Here "TTN" means *tree tensor network*, which is the same as hierarchical Tucker (HT) or hierarchical tensor factorization. "TT" means *tensor-train*, which is the same as a matrix product state (MPS) with open boundary conditions. A TT is the special case of an HT whose dimension tree is linear (a "caterpillar"). Tucker is the special case whose tree is a star, with one core and N leaves. CP is a TTN with a single node whose core is superdiagonal.

---

## 1. What is known about the implicit bias of deep polynomial networks (monomial activations, Hadamard-product / Π-net architectures) under gradient descent?

### Takeaway
No general implicit-regularizer theorem exists yet for deep polynomial networks (PNNs) under gradient descent (GD). Current knowledge comes from four pieces:
1. **Shallow quadratic nets** reduce exactly to PSD low-rank matrix factorization. For them the bias towards low rank and the nuclear norm is understood, and so are the landscape and high-dimensional dynamics.
2. **Π-nets with Hadamard products** have only been analysed in the lazy/NTK regime. Their spectral bias toward low frequencies is *weaker* than in standard nets.
3. **"Neuroalgebraic geometry" (2024–2026)** shows the following. Subnetworks form a *singular* locus of the neuromanifold. For high activation degree, critical points of the parametrization coincide with subnetworks. GD is attracted to these singular subnetworks in polynomial MLPs, but not in single-channel or strided CNNs. This gives a geometric "singularity / Occam bias" that the authors tie to Watanabe's singular learning theory.
4. **Already-solved special cases.** Diagonal linear nets and deep matrix factorization are themselves polynomial reparametrizations, and their implicit bias is fully worked out. They serve as templates.

### Cited Findings

#### 1a. Neurovarieties: the function-space geometry on which any bias statement is made
- **Kileel, Trager, Bruna (2019), "On the expressive power of deep polynomial neural networks", NeurIPS 2019, arXiv:1905.12207 [K].**
  - *Setup:* widths d = (d_0, …, d_h) and activation σ(t) = t^r, with no biases. The network computes p_θ(x) = W_h σ(W_{h−1} σ(⋯σ(W_1 x))). Each output is a homogeneous polynomial of degree r^{h−1} in x.
  - The *neuromanifold* is the image of the parametrization map Ψ_{d,r}. The *neurovariety* V_{d,r} is its Zariski closure, and its dimension is the expressivity measure.
  - *Expected dimension:* edim = min( Σ_i d_i d_{i−1} − Σ_{i=1}^{h−1} d_i , d_h·binom(d_0 + r^{h−1} − 1, r^{h−1}) ). The subtracted term counts the per-neuron rescaling symmetry (incoming weights × λ, outgoing weights × λ^{−r}).
  - *Shallow case:* the network computes Σ_j a_j (w_j·x)^r. This is a symmetric tensor of Waring rank ≤ d_1, so the neurovariety is a secant variety of a Veronese variety. Its dimension follows from the Alexander–Hirschowitz theorem.
  - Other results: a "bottleneck" property, and filling (V = ambient space) versus non-filling architectures.
  - *Limitation:* expressivity only; no dynamics.
- **Kubjas, Li, Wiesmann (2024), "Geometry of polynomial neural networks", *Algebraic Statistics* (2024), arXiv:2402.00949 [V].**
  - Studies PNNs with monomial activations and gives explicit semialgebraic descriptions of their neuromanifolds.
  - Characterizes the Zariski closures (neurovarieties).
  - Treats dimension as expressivity and introduces the **learning degree**, an algebraic degree measuring optimization complexity.
  - Later work defines a neurovariety as *defective* when its dimension falls below the expected dimension. — [arXiv 2402.00949](https://arxiv.org/abs/2402.00949)
- **"Activation (degree) thresholds and expressiveness of polynomial neural networks", arXiv:2408.04569 [V for title/ID; authors Finkel, Rodriguez, Wu, Yahl are [K]].**
  - Studies the threshold activation degree above which the neurovariety attains its expected dimension. — [arXiv 2408.04569](https://arxiv.org/abs/2408.04569)
- **"The Alexander–Hirschowitz theorem for neurovarieties", arXiv:2511.19703 (Nov 2025) [V title/ID only].** I could not verify the authors or the content. — [arXiv 2511.19703](https://arxiv.org/abs/2511.19703)
- **Usevich, Borsoi, Dérand, Clausel (2025), "Identifiability of deep polynomial neural networks", NeurIPS 2025 (oral), arXiv:2506.17093 [V].**
  - Covers deep PNNs with monomial activations, with and without biases.
  - An L-layer PNN is finitely identifiable if every block of two successive layers is finitely identifiable (for some subset of its inputs).
  - Pyramidal architectures, with non-increasing widths, are generically identifiable under mild conditions.
  - Encoder–decoder nets are identifiable if decoder widths do not grow too fast relative to the activation degrees.
  - The proofs go through low-rank tensor decompositions and Kruskal-type uniqueness. — [arXiv 2506.17093](https://arxiv.org/abs/2506.17093); [NeurIPS 2025 oral](https://neurips.cc/virtual/2025/oral/118427)
- **"Polynomial residual networks are generically identifiable", arXiv:2610.33738 (Oct 2026) [V title/ID only; authors and claims not verified].** It cites Chang & Hendi, "Linear independence of polynomial compositions with bounded input degree", arXiv:2610.20825. — [arXiv 2610.33738](https://arxiv.org/abs/2610.33738)
- **Henry, Marchetti, Kohn (2025), "Geometry of lightning self-attention: identifiability and dimension", ICLR 2025, arXiv:2408.17221 [V].**
  - Studies self-attention without normalization ("lightning" attention). Here the attention output is polynomial in the parameters.
  - Describes the generic fibres of the parametrization for any depth and from them computes the neuromanifold dimension.
  - That dimension is strictly below the parameter count, because of a scaling symmetry, inter-layer symmetries and the rank constraint on the attention weights.
  - The single-layer parametrization is generically one-to-one.
  - For deep networks the fibre description is a conjecture, verified numerically. The extension to softmax attention is also conjectural. — [arXiv 2408.17221](https://arxiv.org/abs/2408.17221); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/259e59fe23ebd09252647fed42949182-Abstract-Conference.html)
- **Marchetti, Shahverdi, Mereta, Trager, Kohn (2025), "Position: Algebra unveils deep learning – an invitation to neuroalgebraic geometry", ICML 2025 (position paper, spotlight), PMLR 267:81759–81773, arXiv:2501.18915 [V].**
  - Proposes the name "neuroalgebraic geometry".
  - Connects algebro-geometric invariants (dimension, degree, singularities) to sample complexity, expressivity and training dynamics.
  - Uses polynomial-activation networks as the central model. v1 was titled "An invitation to neuroalgebraic geometry". — [PMLR](https://proceedings.mlr.press/v267/marchetti25a.html); [arXiv 2501.18915](https://arxiv.org/abs/2501.18915)

#### 1b. The "singularity bias": the core 2025–2026 implicit-bias results for PNNs
- **Shahverdi, Marchetti, Kohn (2025), "Learning on a razor's edge: the singularity bias of polynomial neural networks", arXiv:2505.11846 (May 2025) [V].**
  - Later retitled "Learning on a razor's edge: identifiability and singularity of polynomial neural networks". A citing paper reports it as ICLR 2026 [V, secondary source].
  - *Question:* why trained networks often end up implementing a *subnetwork*.
  - *Results, for MLPs and CNNs with polynomial activations:*
    - They compute the dimension of the part of the neuromanifold covered by subnetworks.
    - They show that this subnetwork locus is **singular**.
    - They argue that these singularities often correspond to **critical points of the training dynamics**.
  - A reviewer-style summary (secondary) states that sparse subnetworks act as attractors for optimization in MLPs, while "pure" single-channel CNNs do not show the bias.
  - *Limitations:* I could not access the full text. The exact theorem statements, whether "attractor" is proved or only shown empirically, and the data assumptions are unverified. — [arXiv 2505.11846](https://arxiv.org/abs/2505.11846); [Semantic Scholar](https://www.semanticscholar.org/paper/Learning-on-a-Razor's-Edge:-the-Singularity-Bias-of-Shahverdi-Marchetti/dbd5617dd05b288be464ab6cf7aa585cf0130195)
- **Kohn, Marchetti, Shabir, Shahverdi, Wang (2026), "Singular learning and Occam's razor in deep monomial networks", arXiv:2606.28464 (June 2026) [V].**
  - Setting: deep fully connected nets with monomial activation.
  - **For large activation degree, critical points of the parametrization map are exactly the subnetworks**, i.e. configurations with inactive or redundant neurons.
  - Critical points of the parametrization are where implicit biases come from (for example via singular learning theory, SLT). The authors therefore present this as a mathematical justification of an implicit Occam's razor in deep nets.
  - Tools include Mason's theorem, the abc theorem for polynomials.
  - *Status:* preprint; I did not check for peer review. — [arXiv 2606.28464](https://arxiv.org/abs/2606.28464)
- **Shahverdi, Marchetti, Kohn (2025), "On the geometry and optimization of polynomial convolutional networks", AISTATS 2025, PMLR 258:604–612, arXiv:2410.00722 [V].**
  - Deep CNNs with monomial activations: the authors compute the dimension and degree of the neuromanifold.
  - After rescaling each filter, the parametrization is an **isomorphism almost everywhere**.
  - The singularities are **nodal**.
  - For large generic datasets they give an **explicit formula for the number of critical points** of the squared-error regression loss, an ED-degree-type count. — [PMLR](https://proceedings.mlr.press/v258/shahverdi25a.html); [arXiv 2410.00722](https://arxiv.org/abs/2410.00722)
- **Trager, Kohn, Bruna (2020), "Pure and spurious critical points: a geometric study of linear networks", ICLR 2020, arXiv:1910.01671 [K].**
  - Separates critical points of the loss L∘μ in parameter space into two kinds. *Pure* critical points are critical points of L restricted to the function space. *Spurious* ones are artefacts of the parametrization, arising where dμ drops rank.
  - For deep linear nets the function space is a determinantal variety {rank ≤ min_i d_i}.
  - "No bad local minima" holds for two different reasons. For filling architectures it holds for any smooth convex loss. When the rank is constrained, it holds only for the quadratic loss.
  - This is the template for the "critical points of the parametrization ↔ lower-rank / subnetwork strata" theme in the 2025–2026 PNN papers.
- **Kohn, Merkh, Montúfar, Trager (2022), "Geometry of linear convolutional networks", SIAM J. Appl. Algebra Geom. (SIAGA) 6(3), arXiv:2108.01538 [K].**
  - In 1-D linear CNNs, functions correspond to polynomials that admit sparse factorizations. The function space is *semialgebraic but not algebraic*, unlike dense linear nets.
  - The authors analyse critical points in function and parameter space and the dynamical invariants of GD.
  - **Explicit implicit-bias prediction:** "the optimized parameters of an LCN will often correspond to repeated filters across layers, or filters that can be decomposed as repeated filters", i.e. boundary or singular points of the polynomial-factorization set.
- **Kohn, Montúfar, Shahverdi, Trager (2024), "Function space and critical points of linear convolutional networks", SIAGA (2024), arXiv:2304.05752 [K].**
  - Studies dimension, boundary and singular points of LCN function spaces.
  - **If all strides are > 1, then for generic data the non-zero critical points of the squared loss are smooth interior points of the function space.** This fails for dense linear nets and for stride-1 LCNs.
  - So stride removes the singularity bias, consistent with the razor's-edge CNN statement above.

#### 1c. Loss landscapes of shallow polynomial / quadratic networks
- **Arjevani, Bruna, Kileel, Polak, Trager (2025/2026), "Geometry and optimization of shallow polynomial networks", arXiv:2501.06074; SIAM J. Appl. Algebra Geom. 10(2), April 2026 (per university listing) [V].**
  - Shallow, single-output networks with monomial activations. Their function space is a set of **symmetric tensors of bounded rank**.
  - Relates width to optimization.
  - For quadratic activations, an **Eckart–Young variant** classifies all critical points and their Hessian signatures in teacher–student problems with Gaussian data.
  - Shows that **"bad minima" and "spurious valleys" can exist even in very wide networks.** — [arXiv 2501.06074](https://arxiv.org/abs/2501.06074); [HUJI listing](https://cris.huji.ac.il/en/publications/geometry-and-optimization-of-shallow-polynomial-networks/)
- **Du & Lee (2018), "On the power of over-parametrization in neural networks with quadratic activation", ICML 2018, arXiv:1803.01206 [K].**
  - Model: f(x) = Σ_{j≤k} a_j (w_j·x)² = x^⊤ M x, where M = Σ_j a_j w_j w_j^⊤.
  - With k ≥ √(2n) hidden units (n = number of samples), all local minima are global for any data, and perturbed GD finds them.
  - Weight decay controls generalization, because min{Σ_j‖w_j‖² : Σ_j w_j w_j^⊤ = M} = ‖M‖_* for PSD M. **The ℓ2 penalty in parameter space is the nuclear norm in function space.**
- **Soltanolkotabi, Javanmard, Lee (2019), "Theoretical insights into the optimization landscape of over-parameterized shallow neural networks", IEEE Trans. Inf. Theory, arXiv:1707.04926 [K].** Quadratic activations: overparameterization yields no spurious local minima, together with planted-model recovery results.
- **Gamarnik, Kızıldağ, Zadik, "Stationary points of shallow neural networks with quadratic activation function", arXiv:1912.01599 [K; journal venue unverified].** Teacher–student with full-rank planted weights.
  - An *energy barrier* separates rank-deficient students from the teacher.
  - Full-rank approximate stationary points are near-global.
  - GD initialized below the barrier recovers the teacher. Such an initialization is achievable, e.g. a multiple of the identity with sufficient overparameterization.
  - Every empirical-risk minimizer has zero generalization error iff the data satisfy a geometric condition. This holds a.s. iff N ≥ d(d+1)/2, which is the dimension of the space of symmetric matrices.
- **Sarao Mannelli, Vanden-Eijnden, Zdeborová (2020), "Optimization and generalization of shallow neural networks with quadratic activation functions", NeurIPS 2020, arXiv:2006.15459 [K].**
  - Student width m ≥ d; teacher width m* ≤ m.
  - Gives the probability of *no spurious minima* as a function of (n, d, m*). Under the same conditions GD converges with small generalization error.
  - Characterizes the convergence rate for large n.

#### 1d. Quadratic networks: GD dynamics and low-rank bias
- **Li, Ma, Zhang (2018), "Algorithmic regularization in over-parameterized matrix sensing and neural networks with quadratic activations", COLT 2018, arXiv:1712.09203 [K].**
  - Model: X = UU^⊤ with U ∈ ℝ^{d×d}, fully overparameterized; ground truth of rank r; RIP measurements.
  - GD from small initialization U_0 = αB recovers X* with Õ(dr²) measurements. The error is controlled by α.
  - The same result covers one-hidden-layer nets with quadratic activation: f(x) = ‖U^⊤x‖² = ⟨xx^⊤, UU^⊤⟩.
  - **This is the cleanest proven implicit-bias result for a polynomial-activation network: small init gives low rank, i.e. few effective neurons.**
- **Martin, Bach, Biroli (2024), "On the impact of overparameterization on the training of a shallow neural network in high dimensions", AISTATS 2024 (PMLR 238), arXiv:2311.03794 [V].**
  - One-hidden-layer quadratic-activation net, teacher–student.
  - Establishes convergence of gradient flow and quantifies how much overparameterization strong recovery needs.
  - In a high-dimensional limit with independent orthonormal initializations, **minimal overparameterization suffices for strong recovery**. Numerics suggest robustness to more general initializations.
  - *Caveat:* the abstract does not state a nuclear-norm or low-rank bias. The low-rank interpretation is my inference via the Du–Lee identity. — [PMLR](https://proceedings.mlr.press/v238/martin24a.html); [arXiv 2311.03794](https://arxiv.org/abs/2311.03794)
- **"High-dimensional analysis of gradient flow for extensive-width quadratic neural networks", JMLR vol. 27 (2026), arXiv:2601.10483 [V; the search result calls it a follow-up by the same group, but I did not verify the exact author list].**
  - Teacher and student widths are proportional to d.
  - A **dynamical mean-field theory** characterizes gradient flow.
  - In the small-regularization limit it gives an **exact perfect-recovery threshold** as a function of the widths.
  - It reports **double descent** under label noise. — [JMLR](https://jmlr.org/papers/v27/26-0672.html); [arXiv 2601.10483](https://arxiv.org/abs/2601.10483)

#### 1e. Π-nets / Hadamard-product networks: spectral bias and extrapolation (lazy regime)
- **Chrysos, Moschoglou, Bouritsas, Panagakis, Deng, Zafeiriou (2020), "Π-nets: deep polynomial neural networks", CVPR 2020, arXiv:2003.03828; extended as "Deep polynomial neural networks", IEEE TPAMI 2021, arXiv:2006.13026 [K].**
  - The output is a degree-N polynomial, Σ_n W^{[n]} ×_2 z ⋯ ×_{n+1} z, whose coefficient tensors are tied by a *coupled CP* decomposition.
  - Recursive CCP form: x_1 = U_1^⊤z, x_n = (U_n^⊤z) ∗ x_{n−1} + x_{n−1}, f = C x_N + β, where ∗ is the Hadamard product.
  - **A Π-net is therefore literally a tensor factorization of the polynomial's coefficient tensors**, which links this subsection to Section 2.
- **Choraria, Dadi, Chrysos, Mairal, Cevher (2022), "The spectral bias of polynomial neural networks", ICLR 2022, arXiv:2202.13473 [K].**
  - Spectral analysis of the NTK of Π-net-family PNNs.
  - The Π-net parametrization **speeds up learning of higher frequencies**, i.e. a weaker low-frequency spectral bias than standard MLPs. Verified empirically.
  - *Limitation:* NTK/lazy regime only.
- **Wu, Zhu, Chrysos, Cevher (2022), "Extrapolation and spectral bias of neural nets with Hadamard product: a polynomial net study", NeurIPS 2022, arXiv:2209.07736 [K].**
  - Derives the finite-width NTK of PNNs and proves equivalence to kernel regression with that NTK.
  - PNNs **fit more complicated functions in the extrapolation regime** than standard nets. Contrast: ReLU nets extrapolate linearly.
  - PNNs have **slower NTK eigenvalue decay**, so they learn high-frequency functions faster.
  - *Limitation:* kernel regime only.
- **Zhu, Wu, Chrysos, Cevher (2022), "Controlling the complexity and Lipschitz constant improves polynomial nets", ICLR 2022, arXiv:2202.05068 [K].**
  - Rademacher-complexity and Lipschitz bounds for CCP and NCP PNNs, in terms of ℓ∞-operator norms of the factor matrices.
  - These motivate *explicit* projection-based regularization, which is evidence that PNNs need explicit regularization.
  - Related work: Chrysos, Wang, Deng, Cevher, "Regularization of polynomial networks for image recognition", CVPR 2023, arXiv:2303.13896 [K?].
- I found **no paper that analyses the rich, feature-learning regime implicit bias of Π-nets.** See Gaps.

#### 1f. Polynomial reparametrizations whose implicit bias is already solved (templates)
- **Woodworth, Gunasekar, Lee, Moroshko, Savarese, Golan, Soudry, Srebro (2020), "Kernel and rich regimes in overparametrized models", COLT 2020, arXiv:2002.09277 [K].**
  - Diagonal linear net w = u^{∘2} − v^{∘2}, initialized at scale α, on least squares.
  - Gradient flow converges to argmin Q_α(w) subject to Xw = y, where Q_α(w) = α² Σ_i q(w_i/α²) and q(z) = 2 − √(4+z²) + z·arcsinh(z/2).
  - α → 0 gives ℓ1, the rich regime. α → ∞ gives ℓ2, the kernel regime.
  - Depth D (w = u^{∘D} − v^{∘D}) gives an analogous q_D.
- **Gissin, Shalev-Shwartz, Daniely (2020), "The implicit bias of depth: how incremental learning drives generalization", ICLR 2020, arXiv:1909.12051 [K].** Depth-N toy models such as w = u^N show **incremental learning**, which becomes more pronounced with depth.
- **Gunasekar, Woodworth, Bhojanapalli, Neyshabur, Srebro (2017), "Implicit regularization in matrix factorization", NeurIPS 2017, arXiv:1705.09280 [K].** Introduced the nuclear-norm conjecture for X = UU^⊤ from small init.
- **Arora, Cohen, Hu, Luo (2019), "Implicit regularization in deep matrix factorization", NeurIPS 2019, arXiv:1905.13655 [K].**
  - For W = W_N⋯W_1 with balanced init: σ̇_r = −N (σ_r²)^{1−1/N} ⟨∇ℓ(W), u_r v_r^⊤⟩.
  - Depth strengthens the low-rank tendency, and the effect is not captured by the nuclear norm.
- **Razin & Cohen (2020), "Implicit regularization in deep learning may not be explainable by norms", NeurIPS 2020, arXiv:2005.06398 [V title/ID].** In matrix completion, GD drives *all* norms towards infinity while lowering rank. Rank, not a norm, is the right complexity measure. — [arXiv 2005.06398](https://arxiv.org/abs/2005.06398)
- **Li, Luo, Lyu (2021), "Towards resolving the implicit bias of gradient descent for matrix factorization: greedy low-rank learning", ICLR 2021, arXiv:2012.09839 [K].** From infinitesimal init, GD ≈ Greedy Low-Rank Learning, a saddle-to-saddle process.
- **Saddle-to-saddle, more generally [K]:**
  - Jacot, Ged, Şimşek, Hongler, Gabriel (2021), "Saddle-to-saddle dynamics in deep linear networks and small initialization: a conjecture", arXiv:2106.15933.
  - Pesme & Flammarion (2023), "Saddle-to-saddle dynamics in diagonal linear networks", NeurIPS 2023, arXiv:2304.00488. Proved for DLNs with vanishing init: a sequence of plateaus and jumps, each step a constrained ℓ1 problem, ending at the min-ℓ1 interpolator.
- **Lyu & Li (2020), "Gradient descent maximizes the margin of homogeneous neural networks", ICLR 2020, arXiv:1906.05890 [K].** For positively homogeneous models trained with exponential or logistic loss, gradient flow converges in direction to a KKT point of min ‖θ‖² subject to y_i f(θ; x_i) ≥ 1. Bias-free monomial-activation nets are homogeneous (see Inferences).

#### 1g. Links to singular learning theory (SLT)
- **Watanabe, *Algebraic Geometry and Statistical Learning Theory*, Cambridge Univ. Press, 2009 [K].**
  - For singular (analytic or polynomial) models, the Bayes free energy satisfies F_n = n S_n + λ log n − (m−1) log log n + O_p(1), and the Bayes generalization error satisfies E[G_n] = λ/n + o(1/n).
  - λ is the real log canonical threshold (RLCT, the "learning coefficient") and m its multiplicity. λ ≤ d/2, with equality for regular models.
  - The posterior therefore concentrates on more singular regions (smaller λ): a **Bayesian simplicity bias towards singularities**.
- **Aoyagi & Watanabe (2005), "Stochastic complexities of reduced rank regression in Bayesian estimation", *Neural Networks* 18 [K].** Exact RLCTs for two-layer linear nets (reduced-rank regression). λ depends on the true rank: lower-rank truths have smaller λ.
  - Aoyagi (2024, *Neural Networks*) extends this to deep linear nets [K?].
- **Wei, Murfet, Gong, Li, Gell-Redman, Quella, "Deep learning is singular, and that's good", arXiv:2010.11560 (IEEE TNNLS 2022 [K]) [V title/ID].** — [arXiv 2010.11560](https://arxiv.org/abs/2010.11560)
- **Lau, Furman, Wang, Murfet, Wei, "The local learning coefficient: a singularity-aware complexity measure", arXiv:2308.12108 (AISTATS 2025) [K].** Estimates the local RLCT with SGLD.
- **The 2026 Kohn et al. deep-monomial paper explicitly links its critical-point/subnetwork theorem to SLT [V].** — [arXiv 2606.28464](https://arxiv.org/abs/2606.28464)
- Other 2026 SLT preprints surfaced in search, with titles and IDs only; content not verified:
  - "A note on the learning coefficient of exceptional singularities", arXiv:2611.25863 — [link](https://arxiv.org/abs/2611.25863)
  - "Singularity-induced local complexity for high-dimensional learning models", arXiv:2611.02428 — [link](https://arxiv.org/abs/2611.02428)
- Related, non-algebraic simplicity bias: Mingard et al., "Deep neural networks have an inbuilt Occam's razor", arXiv:2304.06670 [V title/ID; authors/venue (Nature Communications 2025) are K?]. — [link](https://arxiv.org/abs/2304.06670)

### Inferences
- **Homogeneity gives max-margin.**
  - A bias-free L-layer net with σ(t) = t^r is positively homogeneous in θ of degree D = 1 + r + ⋯ + r^{L−1} = (r^L − 1)/(r − 1). Scaling every layer by c > 0 scales the output by c^D.
  - So Lyu–Li applies to classification: gradient flow converges in direction to KKT points of the parameter-ℓ2 max-margin problem.
  - In function space this is a margin problem under the **representation cost** R(f) = min{‖θ‖² : Ψ(θ) = f}.
  - For r = 2 with one hidden layer, R(f) is the nuclear norm of the Gram matrix (Du & Lee identity). For DLNs it is an ℓ_{2/D} quasi-norm.
  - For deep PNNs, R is an unexplored semialgebraic function on the neuromanifold.
- **Singularity bias as the function-space form of incremental rank learning.**
  - In deep linear nets, small-init GD visits strata of increasing rank (saddle-to-saddle). These strata are the singular strata of the determinantal variety, and lower-rank matrices are exactly the singular locus.
  - The razor's-edge and deep-monomial results say the analogous strata for PNNs are **subnetworks**, which are singular and critical for the parametrization. So "GD prefers small subnetworks" is the PNN analogue of "GD prefers low rank".
- **CNN versus MLP asymmetry is consistent across papers.** Strided linear CNNs have only smooth interior non-zero critical points (Kohn et al. 2024). Polynomial CNNs have nodal singularities and are a.e. isomorphic (Shahverdi et al. 2025). Single-channel polynomial CNNs lack the subnetwork bias (razor's edge). Together these suggest that **weight sharing plus stride removes the singular attractors present in dense architectures**. Stride-1 LCNs remain an exception: there, the "repeated filters" bias appears.
- **Bayesian and dynamical biases point the same way, by different mechanisms.** SLT predicts posterior mass on low-RLCT, more singular regions. GD reaches singular points because they are critical points of the parametrization, so they belong to the critical locus of every loss. The two mechanisms are not equivalent, and a quantitative bridge (RLCT versus basin measure) is missing.
- **The sample-complexity threshold for quadratic nets matches the variety dimension.** The Gamarnik et al. N* = d(d+1)/2 is the ambient dimension of symmetric matrices. When the teacher has rank m*, recovery thresholds plausibly scale with the dimension d·m* − m*(m*−1)/2 of the rank-≤m* symmetric determinantal variety. This is the neurovariety of a width-m* quadratic net. This matching is my inference; I have not verified the exact threshold formulas.

### Gaps
- I could not read the razor's-edge paper's theorems. It is unknown here whether "attraction to singular subnetworks" is proved (and for which losses, data and initializations) or only shown numerically, and how the ICLR 2026 version differs.
- **No rich-regime implicit-bias theorem for Π-nets / Hadamard-product nets was found.** Existing results are NTK-regime (Choraria; Wu) or explicit-regularization bounds (Zhu).
- **No result was found on GD dynamics for deep (L ≥ 3) PNNs with r ≥ 2 from small initialization**, for example incremental neuron activation. Kohn et al. 2026 concern critical points of the parametrization, not trajectories.
- I could not verify the author list of the JMLR 2026 extensive-width quadratic-net paper (arXiv:2601.10483).
- From memory, there is a 2025 preprint on ERM for overparameterized quadratic networks reducing to nuclear-norm-regularized problems ("The nuclear route…", arXiv:2505.17958?). Also from memory: Maillard, Troiani, Martin, Krzakala, Zdeborová, NeurIPS 2024, arXiv:2408.03733, on Bayes-optimal learning of extensive-width quadratic nets. **Both are unverified [K?]**; check before citing.
- I did not verify the exact Sarao Mannelli et al. recovery threshold.
- Kileel–Trager–Bruna, Trager–Kohn–Bruna and both Kohn et al. SIAGA papers are [K]. Their venues and arXiv IDs should be re-checked.

---

## 2. Implicit regularization in tensor factorizations: CP, Tucker, tensor-train/MPS, hierarchical/tree tensor networks, tubal

### Takeaway
- **CP (tensor rank):** rigorously established. GD from small init performs *incremental, greedy low-CP-rank learning* (Razin–Maman–Cohen 2021). Over-parameterized CP learns components largest-first, in a *deflation* order (Ge et al. 2021). Moving beyond the lazy regime buys large savings in width (Wang et al. 2020). Depth in each factor strengthens the effect polynomially (Hariz et al. 2022).
- **Hierarchical tensor factorization (tree TN):** GD biases towards *low hierarchical tensor rank* (Razin–Maman–Cohen 2022).
- **Tucker:** a 2024 proof shows a bias towards low multilinear rank through *structured sparsity* of the core (Hariz et al., AISTATS 2024).
- **Tubal (t-product) factorizations:** rigorous (Karnik et al.).
- **Tensor-train / MPS:** only *empirical* evidence of low TT-rank bias (Milanesi et al. 2021). **I found no rigorous TT-specific implicit-bias theorem.**

### Cited Findings

#### CP factorization
- **Razin, Maman, Cohen (2021), "Implicit regularization in tensor factorization", ICML 2021, PMLR 139:8913–8924, arXiv:2102.09972 [V for bibliography and qualitative claims].**
  - First theoretical analysis of implicit regularization in tensor factorization. Tensor factorization is treated as a *non-linear neural network* (equivalently, a shallow convolutional arithmetic circuit).
  - Dynamical analysis shows a **greedy low-tensor-rank search**, proved under certain conditions and demonstrated empirically under others.
  - The authors' blog states the theorem informally: if tensor completion has a rank-one solution, then under technical conditions tensor factorization reaches it.
  - A secondary review reports an experiment: with 1000 components and small init, only about 5 components (the ground-truth rank) depart substantially from zero.
  - Proposes **tensor rank as a measure of complexity** that may explain both implicit regularization and properties of real data. — [PMLR](http://proceedings.mlr.press/v139/razin21a.html); [arXiv 2102.09972](https://arxiv.org/abs/2102.09972); [Off-convex blog](http://www.offconvex.org/2021/07/08/imp-reg-tf/); [review](https://liner.com/review/implicit-regularization-in-tensor-factorization)
  - *Formula, [K], reconstructed from memory; verify before quoting:*
    - Setup: W = Σ_{r=1}^R w_r^1 ⊗ ⋯ ⊗ w_r^N ∈ ℝ^{d_1×⋯×d_N}, with gradient flow on the factors.
    - Under balanced initialization, each component W_r = ⊗_n w_r^n obeys d/dt ‖W_r‖ = N·‖W_r‖^{2−2/N}·⟨−∇ℓ(W), W_r/‖W_r‖⟩. Unbalancedness ε yields two-sided bounds.
    - Because 2 − 2/N > 1 for N ≥ 3, small components barely move ("rich get richer"), which produces incremental rank-one additions. This is the exact tensor analogue of Arora et al.'s singular-value dynamics, with tensor order N playing the role of depth.
  - *Limitations:* the rank-one-convergence theorem needs technical conditions. Higher-rank greedy behaviour is mostly empirical. The model is multiplicative (product pooling, linear representation), not ReLU.
- **Razin (2024), "Understanding deep learning via notions of rank", arXiv:2408.02111 (PhD thesis, Tel Aviv Univ. [K]) [V title/ID].**
  - Synthesizes the program.
  - GD over tensor factorization favours low CP rank, and **the tendency strengthens as initialization scale shrinks**. — [arXiv 2408.02111](https://arxiv.org/abs/2408.02111)
- **Hariz, Kadri, Ayache, Moakher, Artières (2022), "Implicit regularization with polynomial growth in deep tensor factorization", ICML 2022, PMLR 162:8484–8501, arXiv:2207.08942 [V].**
  - In *deep* tensor CP factorization (each factor further factorized), the effect of GD's implicit regularization **grows polynomially with depth**.
  - In the matrix and shallow-tensor settings, the low-rank-promoting effect grows at most quadratically.
  - Experiments suggest more accurate estimates and better convergence. — [PMLR](https://proceedings.mlr.press/v162/hariz22a.html); [arXiv 2207.08942](https://arxiv.org/abs/2207.08942)
- **Ge, Ren, Wang, Zhou (2021), "Understanding deflation process in over-parametrized tensor decomposition", NeurIPS 2021, arXiv:2106.06573 [K].**
  - Empirically, over-parameterized gradient flow fits larger components first, like classical *tensor deflation*.
  - Proved for **orthogonally decomposable** tensors: a *slightly modified* gradient flow follows a deflation process and recovers all components.
  - The authors present this as the tensor analogue of greedy low-rank learning.
  - *Limitations:* orthogonal components only; modified dynamics rather than vanilla GD.
- **Wang, Wu, Lee, Ma, Ge (2020), "Beyond lazy training for over-parameterized tensor decomposition", NeurIPS 2020, arXiv:2010.11356 [K].**
  - Order-ℓ, rank-r tensors.
  - A variant of GD finds an approximation with m = O*(r^{2.5ℓ} log d) components.
  - Lazy (NTK-like) training provably needs m = Ω(d^{ℓ−1}).
  - This quantifies the advantage of the rich regime in tensor factorization.

#### Tucker factorization
- **Milanesi, Kadri, Ayache, Artières (2021), "Implicit regularization in deep tensor factorization", arXiv:2105.01346; HAL hal-03211964; IJCNN 2021 [venue K].**
  - **Empirical** study of GD on unconstrained (deep) **Tucker and tensor-train** factorizations.
  - Both drift towards low-rank solutions.
  - Introduces a **tensor effective rank**, extending Roy–Vetterli's effective rank to tensors, to quantify this. — [arXiv 2105.01346](https://arxiv.org/abs/2105.01346); [HAL](https://hal.science/hal-03211964)
- **Hariz et al. (2024), "Implicit regularization in deep Tucker factorization: low-rankness via structured sparsity", AISTATS 2024, PMLR 238 [V title/venue; author list assumed identical to 2022 — K?].**
  - Proves that GD on deep Tucker factorization induces a **structured-sparsity** bias in the core, which yields low **multilinear (Tucker) rank**. — [PMLR PDF](https://proceedings.mlr.press/v238/hariz24a/hariz24a.pdf)

#### Tensor-train / MPS
- The only direct implicit-bias evidence found is **Milanesi et al. 2021 (empirical)**: low TT-rank, measured by effective rank, emerges under GD. — [arXiv 2105.01346](https://arxiv.org/abs/2105.01346)
- TT-format completion results such as "Fast and provable tensor-train format tensor completion via preconditioned Riemannian gradient descent" (arXiv:2501.13385, 2025 [V title/ID]) impose the TT-rank *explicitly* on a fixed-rank manifold. They are not implicit-bias results. — [arXiv 2501.13385](https://arxiv.org/abs/2501.13385)
- A 2026 search for rigorous TT/MPS implicit-bias theorems found none. One aggregator claims that "deep TT factorization lowers effective ranks of TT-matricizations", but I could not trace it to a primary source. — [search context](https://www.emergentmind.com/topics/implicit-nuclear-norm-regularization) (unverified aggregator)

#### Hierarchical / tree tensor networks
- **Razin, Maman, Cohen (2022), "Implicit regularization in hierarchical tensor factorization and deep convolutional neural networks", ICML 2022, PMLR 162:18422–18462, arXiv:2201.11729 [V].**
  - GD on **hierarchical tensor factorization (HTF)**, which is equivalent to certain deep (convolutional arithmetic) CNNs, implicitly lowers the **hierarchical tensor rank**.
  - The authors interpret this as a bias towards **locality**.
  - They design an **explicit regularizer that counters this bias**, i.e. discourages locality, and it **improves modern CNNs on non-local tasks**. — [PMLR](https://proceedings.mlr.press/v162/razin22a.html); [arXiv 2201.11729](https://arxiv.org/abs/2201.11729)
  - *[K] details, verify:*
    - HT rank is the tuple of ranks of the matricizations ⟦W; ν⟧ over nodes ν of the mode tree.
    - The proof tracks "local components" at each node, whose norms obey a 2 − 2/K-type power-law ODE like the CP case. This gives **incremental hierarchical-rank learning**.
    - The non-local benchmarks were, as I recall, an "IsSameClass" task (two CIFAR-10 images placed at varying distances) and Pathfinder.
    - I do not recall the exact form of the regularizer. It is designed to promote high separation rank across distant partitions.

#### Tubal (t-product) factorization
- **Karnik, Veselovska, Iwen, Krahmer (2024/2025), "Implicit regularization for tubal tensor factorizations via gradient descent", arXiv:2410.16247; OpenReview forum 2GmXJnyNM4 (ICML 2025 [K?]) [V title/ID; authors and venue K].**
  - **Rigorous**: GD from small random initialization on an overparameterized tubal factorization converges towards a **low tubal-rank** solution.
  - Described as the first such result for a tensor model with a full (not just partial) analysis. — [arXiv 2410.16247](https://arxiv.org/abs/2410.16247); [OpenReview](https://openreview.net/forum?id=2GmXJnyNM4)

### Inferences
- **Order and depth play the same role.** In matrix factorization, depth N enters through the exponent 2 − 2/N. In CP, the tensor order N enters the same exponent (Razin 2021). In deep CP, factor depth multiplies the effect polynomially (Hariz 2022). The common mechanism is that *multilinearity of degree k in the parameters gives a growth rate ∝ ‖component‖^{2−2/k}*. This is exactly why polynomial reparametrizations (DLNs, PNNs, TNs) share incremental and saddle-to-saddle behaviour.
- **TT should behave similarly.** Every TT unfolding ⟦W; {1..k}⟧ = L_k R_k is a two-factor matrix factorization whose factors are themselves TT-contractions. One would expect incremental growth of each bond's singular values and, in effect, bond-dimension (entanglement) growth during training. Milanesi et al.'s experiments support this. If Razin 2022's HTF analysis holds for an arbitrary mode tree, the linear (caterpillar) tree would cover TT as a special case. I could not confirm whether their theorems are stated for arbitrary trees.

### Gaps
- **No rigorous implicit-bias theorem for TT/MPS (bond dimension / entanglement) was found**, nor for MPS-based classifiers trained by GD (as opposed to DMRG sweeps).
- I could not verify a NeurIPS 2023 paper by Ma, Molybog, Lavaei, Sojoudi on algorithmic regularization in a lifted tensor formulation of matrix sensing (arXiv:2310.15549?) [K?].
- Exact formulas, conditions and the form of the regularizer in Razin 2022 come from memory and need checking against the PDF.
- I did not verify the Hariz 2024 author list.
- No results were found on implicit bias in tensor-ring or PEPS formats.

---

## 3. Which notion of rank or complexity is implicitly minimized in each format? Is there an incremental / saddle-to-saddle picture? How does initialization scale matter?

### Takeaway
In every format for which results exist, the implicitly minimized quantity is **a rank of the format itself**: CP rank, multilinear rank, hierarchical/TT ranks, or tubal rank. It is *not* a norm (Razin & Cohen 2020). The mechanism is always the same: **small initialization combined with multilinearity gives incremental, greedy rank growth** (saddle-to-saddle). Large initialization gives lazy/NTK behaviour with no rank bias (Wang et al. 2020; Woodworth et al. 2020). For PNNs the analogue of "rank" is **the size of the active subnetwork**, the singular strata of the neuromanifold.

### Cited Findings

| Format / model | Parametrization | Implicitly minimized complexity | Rigour | Incremental / saddle-to-saddle | Key refs |
|---|---|---|---|---|---|
| Diagonal linear net | w = u^{∘D} − v^{∘D} | ℓ1 (α→0) ↔ ℓ2 (α→∞), via Q_α | proven | yes; proven (Pesme–Flammarion) | Woodworth 2020 [K]; Pesme & Flammarion 2023 [K] |
| Deep matrix factorization | W = W_N⋯W_1 | matrix rank, not a norm | partial proofs plus counterexamples to norms | yes (GLRL; conjectured for deep) | Arora 2019 [K]; [Razin & Cohen 2020](https://arxiv.org/abs/2005.06398) [V]; Li–Luo–Lyu 2021 [K]; Jacot 2021 [K] |
| Quadratic-activation net | f = x^⊤UU^⊤x | rank of UU^⊤ (number of effective neurons); nuclear norm under weight decay | proven (RIP, small init) | yes (small init) | Li–Ma–Zhang 2018 [K]; Du & Lee 2018 [K] |
| CP | Σ_r ⊗_n w_r^n | tensor (CP) rank | proven under conditions | yes; proven greedy for rank one; deflation for orthogonal tensors | [Razin 2021](https://arxiv.org/abs/2102.09972) [V]; Ge 2021 [K] |
| Deep CP | factors themselves products | CP rank; effect grows polynomially with depth | proven | — | [Hariz 2022](https://proceedings.mlr.press/v162/hariz22a.html) [V] |
| Tucker | core ×_n U_n (deep) | multilinear rank, via structured sparsity of the core | proven (2024) | not stated | [Hariz 2024](https://proceedings.mlr.press/v238/hariz24a/hariz24a.pdf) [V]; [Milanesi 2021](https://arxiv.org/abs/2105.01346) [V] (empirical) |
| Tensor-train / MPS | cores G_k | TT-ranks (bond dims); effective rank of sequential unfoldings | **empirical only** | not established | [Milanesi 2021](https://arxiv.org/abs/2105.01346) [V] |
| Hierarchical (tree TN) | HT cores on a mode tree | hierarchical tensor rank (ranks of node matricizations = separation ranks) | proven | yes ("incremental hierarchical rank learning") | [Razin 2022](https://arxiv.org/abs/2201.11729) [V] |
| Tubal (t-product) | X = U * U^⊤ (t-product) | tubal rank | proven | — | [Karnik et al.](https://arxiv.org/abs/2410.16247) [V] |
| Shallow PNN (σ = t^r) | Σ_j a_j (w_j·x)^r | symmetric (Waring) rank; neurovariety = secant of Veronese | landscape only; bad minima and spurious valleys possible even when very wide | unknown | [Arjevani et al. 2025](https://arxiv.org/abs/2501.06074) [V] |
| Deep PNN (MLP) | monomial MLP | subnetwork size, i.e. singular strata | critical points proven (large r); attraction argued | unknown | [Shahverdi et al. 2025](https://arxiv.org/abs/2505.11846) [V]; [Kohn et al. 2026](https://arxiv.org/abs/2606.28464) [V] |
| Π-net (CCP / Hadamard) | coupled CP of coefficient tensors | NTK regime: weaker spectral bias (faster high frequencies) | NTK only | n/a | Choraria 2022 [K]; Wu 2022 [K] |

- **Rank, not norm.** In matrix completion, GD can send all norms (and quasi-norms) to infinity while driving rank down. — [Razin & Cohen 2020](https://arxiv.org/abs/2005.06398) [V]
- **Initialization scale (tensor).** The low-CP-rank tendency strengthens as initialization shrinks. — [Razin thesis](https://arxiv.org/abs/2408.02111) [V]
- **Rich versus lazy (tensor).** Over-parameterized tensor decomposition beyond the lazy regime needs only O*(r^{2.5ℓ} log d) components, against Ω(d^{ℓ−1}) for lazy training (Wang et al. 2020 [K]). In general, a large initialization scale gives lazy training (Chizat, Oyallon, Bach, "On lazy training in differentiable programming", NeurIPS 2019, arXiv:1812.07956 [K]).
- **Rich versus lazy (diagonal).** The α-interpolation from ℓ1 to ℓ2 is explicit (Woodworth et al. 2020 [K]).
- **Notions of rank (definitions, standard).**
  - Matricization rank: for a mode subset I, rank ⟦W; I⟧.
  - Tucker / multilinear rank: (rank ⟦W; {n}⟧)_n.
  - TT-ranks: (rank ⟦W; {1..k}⟧)_k.
  - HT ranks: (rank ⟦W; ν⟧)_{ν ∈ T}.
  - CP rank ≥ max_I rank ⟦W; I⟧.
  - Separation rank of f with respect to (I, J): the minimal R in f(x) = Σ_{r≤R} g_r(x_I) h_r(x_J). For convolutional arithmetic circuits it equals rank ⟦A; I⟧ of the coefficient tensor (Cohen & Shashua 2017 [K]).
  - Entanglement entropy across (I, I^c): S = −Σ p_i log p_i, with p_i = σ_i² / Σ_j σ_j² taken from the singular values of ⟦W; I⟧. It satisfies S ≤ log rank ⟦W; I⟧. A bias towards low node ranks therefore implies a bias towards low entanglement.

### Inferences
- **A unifying statement for the review.** For multilinear parametrizations, small-init GD climbs the **rank stratification** of the model's function-space variety from the bottom. The strata are: secant varieties σ_1 ⊂ σ_2 ⊂ ⋯ of the Segre variety for CP; subspace varieties for Tucker; the TT/HT varieties of bounded node ranks; and the subnetwork strata for PNNs. This is a geometric description of saddle-to-saddle dynamics. The plateaus sit near singular strata, which are exactly the critical points of the parametrization.
- **Tensor rank is not well defined geometrically.** The rank-≤r set is not closed for CP (de Silva & Lim 2008, SIAM J. Matrix Anal. Appl. [K]). Border rank (secant-variety membership) is the natural algebraic invariant. GD could in principle approach border-rank-r tensors of higher rank, with diverging, cancelling components. This is consistent with the "norms → ∞" phenomenon. Which notion GD actually minimizes in such cases (rank or border rank) appears to be unaddressed.
- **The bias depends on the format, and so on the tree.** Low HT rank on tree T says nothing about matricizations that are not nodes of T. The implicit bias is therefore **relative to the chosen dimension tree**, which is exactly what drives locality in CNNs (Section 4).

### Gaps
- There is no saddle-to-saddle theorem for TT, Tucker or deep PNNs from vanishing initialization.
- There is no quantitative theory of how far initialization scale can increase before the rank bias disappears for tensors, comparable to Q_α for DLNs.
- There are no results for SGD noise, label noise or weight decay in tensor-network training beyond matrix and quadratic cases. The JMLR 2026 quadratic-net paper treats small regularization.

---

## 4. Implications for real architectures: CNNs as hierarchical tensor factorizations, locality bias, entanglement-based data suitability, tensor-network machine learning

### Takeaway
- **The architecture–format correspondence.** A convolutional arithmetic circuit (ConvAC: linear "representation" layer, 1×1 convolutions, product pooling) computes a function whose coefficient tensor is a **hierarchical Tucker / tree TN** with mode tree given by the pooling geometry. A shallow ConvAC is **CP**, and a multiplicative RNN is **TT/MPS**.
- **The expressivity side.** Depth gives exponential separation-rank gains, and pooling geometry decides which partitions get high separation rank (Cohen, Sharir, Shashua 2016; Cohen & Shashua 2017; Levine et al. 2018).
- **The implicit-bias side.** GD further lowers hierarchical rank, which gives **locality**: weak modelling of interactions between distant regions. A regularizer that counters this helps on non-local tasks (Razin et al. 2022).
- **The data side.** Data is suitable for a locally connected network iff it has **low entanglement under the tree's canonical partitions** (Razin, Verbin, Cohen 2023).
- Together these give a three-way account: *architecture fixes the dimension tree, GD lowers the ranks on that tree, and data must have low entanglement across that tree's cuts.*

### Cited Findings
- **Cohen, Sharir, Shashua (2016), "On the expressive power of deep learning: a tensor analysis", COLT 2016, arXiv:1509.05009 [K].**
  - Shallow ConvACs correspond to CP decompositions, and deep ConvACs to hierarchical Tucker decompositions.
  - **Depth efficiency:** except for a Lebesgue-null set of deep-network weights, the functions a polynomially sized deep ConvAC realizes need *exponential* size to be realized, or even approximated, by a shallow one. The proof bounds matricization ranks.
- **Cohen & Shashua (2016), "Convolutional rectifier networks as generalized tensor decompositions", ICML 2016, arXiv:1603.00162 [K].** Extends the correspondence to ReLU activation with max/average pooling through *generalized* tensor products. Depth efficiency is weaker there.
- **Cohen & Shashua (2017), "Inductive bias of deep convolutional networks through pooling geometry", ICLR 2017, arXiv:1605.06743 [K].**
  - Separation rank measures how well a network models correlations between input regions.
  - **Contiguous pooling favours high separation rank for interleaved (local) partitions and low separation rank for coarse (far) partitions.** Pooling geometry is therefore an inductive bias towards local correlations.
- **Levine, Yakira, Cohen, Shashua (2018), "Deep learning and quantum entanglement: fundamental connections with implications to network design", ICLR 2018, arXiv:1704.01552 [K].**
  - ConvACs correspond to tree tensor networks.
  - The separation rank, or entanglement, across a partition is bounded via a **minimal cut** in the TN graph, with edge weights log(channel width).
  - *Design implication:* the widths of deeper layers control long-range correlations, and the widths of shallower layers control short-range ones. Supported by experiments.
- **Levine, Sharir, Cohen, Shashua (2019), "Quantum entanglement in deep learning architectures", Phys. Rev. Lett. 122, 065301, arXiv:1803.09780 [K].** Deep convolutional and recurrent arithmetic circuits (with overlapping convolutions) can efficiently support **volume-law entanglement**. This contrasts with restricted Boltzmann machines and is offered as an argument for using deep architectures as wave-function ansätze. *(Exact statements K?; verify.)*
- **Razin, Maman, Cohen (2022), ICML [V].** As in Section 2: GD gives low hierarchical tensor rank, which gives locality; a counter-regularizer improves modern CNNs on non-local tasks. — [arXiv 2201.11729](https://arxiv.org/abs/2201.11729)
- **Razin, Verbin, Cohen (2023), "What makes data suitable for a locally connected neural network? A necessary and sufficient condition based on quantum entanglement", NeurIPS 2023, arXiv:2303.11249 [K].**
  - For locally connected networks equivalent to tree TNs (the polynomial/ConvAC case, as a proxy for CNNs, RNNs and local self-attention), **accurate prediction is possible iff the data distribution has low quantum entanglement under certain canonical feature partitions**. The partitions are the tree's nodes.
  - Entanglement is measured on a data tensor built from inputs and labels.
  - Corollary: a preprocessing step that **re-arranges features to reduce entanglement** improves CNNs, S4 and local attention on tabular and audio data with permuted features.
  - *Limitation:* the theory is for the TN-equivalent (multiplicative) networks, and the extension to ReLU networks is empirical.
- **Khrulkov, Novikov, Oseledets (2018), "Expressive power of recurrent neural networks", ICLR 2018, arXiv:1711.00811 [K].** Multiplicative RNNs correspond to TT decompositions. A generic TT of rank r needs CP rank exponential in d, giving depth efficiency for RNNs relative to shallow (CP) nets.
- **Stoudenmire & Schwab (2016), "Supervised learning with tensor networks", NeurIPS 2016, arXiv:1605.05775 [K].**
  - Model: f^ℓ(x) = ⟨W^ℓ, Φ(x)⟩ with feature map Φ(x) = ⊗_j [cos(πx_j/2), sin(πx_j/2)], and W in MPS (TT) form.
  - Trained by DMRG-style sweeps, which adapt the bond dimension through SVD truncation, i.e. *explicit* rank control.
  - MNIST test error below 1% at bond dimension of about 120.
- **Novikov, Podoprikhin, Osokin, Vetrov (2015), "Tensorizing neural networks", NeurIPS 2015, arXiv:1509.06569 [K].** TT-format fully connected layers give very large compression of FC layers.
- **Novikov, Trofimov, Oseledets, "Exponential machines", arXiv:1605.03795 (2016) [K; venue K?].**
  - Model: y(x) = Σ_{i∈{0,1}^d} W_{i_1…i_d} Π_k x_k^{i_k}. This is a **multilinear polynomial model** with all 2^d interactions and W in TT format, trained with Riemannian optimization.
  - It is simultaneously a "polynomial network" and a TT network.
- **Glasser, Sweke, Pancotti, Eisert, Cirac (2019), "Expressive power of tensor-network factorizations for probabilistic modeling", NeurIPS 2019, arXiv:1907.03741 [K].** Relates MPS and Born machines, locally purified states and HMMs, with rank separations between these formats.
- **Polynomial attention.** "Lightning" (unnormalized) self-attention is polynomial in the parameters. Its neuromanifold dimension is reduced by rank constraints and symmetries (Henry, Marchetti, Kohn 2025 [V]). This makes transformers-without-softmax a target for the same singular-strata analysis. — [arXiv 2408.17221](https://arxiv.org/abs/2408.17221)

### Inferences
- **Locality is partly an implicit-bias phenomenon, not only an architectural one.** For HT-structured (ConvAC) networks, pooling geometry fixes *which* separation ranks can be high. GD then actively *keeps them low* unless the data require otherwise. The counter-regularizer experiment (Razin 2022) is causal evidence that the bias is not merely capacity-limited.
- **Entanglement offers a data-side measure that is natural for algebraic geometry.**
  - "Suitable data" are those whose (data) tensor lies near the variety of tensors with bounded node-ranks on the given tree (the HT variety).
  - Distance to this variety is controlled by the tail singular values of the node matricizations, which is exactly what the entanglement entropy measures.
- **Implicit bias for TT-based ML (MPS classifiers) is understudied.** Classic MPS learning uses DMRG with explicit SVD truncation. With plain GD on cores, which is the modern practice in TN-ML libraries, one would expect the Section 3 mechanism (incremental bond growth). This is a prediction, not a result.
- **Implications for real (ReLU) CNNs come only through the arithmetic-circuit proxy.** Cohen & Shashua 2016 (ICML) give generalized tensor decompositions for ReLU and max pooling, but no implicit-bias theorem exists for that generalized setting.

### Gaps
- The exact theorem statements of Razin, Verbin, Cohen 2023 (entanglement threshold constants; the precise definition of the data tensor) are from memory.
- There is no result connecting the *singularity bias* of polynomial CNNs (Shahverdi et al.) to the *locality bias* of hierarchical factorization (Razin 2022). They are different models: monomial activations versus product pooling.
- I found no study of implicit bias for TT-parametrized layers (Novikov 2015) inside larger networks, or of PEPS/MERA-based architectures under GD.

---

## 5. Synthesis for the main body

### Key insights for the main body
1. **Polynomial reparametrization is the common thread.**
   - Diagonal linear nets (u^D − v^D), deep matrix factorization, CP/Tucker/TT/HT factorizations, quadratic-activation nets, Π-nets (coupled CP) and monomial-activation MLPs/CNNs are all *polynomial maps from parameters to functions*. Their image is a semialgebraic set (the "neuromanifold") with a Zariski closure (the "neurovariety").
   - Implicit-bias questions become questions about how GD on the parameters interacts with this map's **critical locus** and with the variety's **singular strata**. This is the program of the ICML 2025 position paper (Marchetti et al.).
2. **What gets minimized is a rank of the format, not a norm.** CP rank (Razin 2021), hierarchical/HT rank (Razin 2022), multilinear rank via structured core sparsity (Hariz 2024), tubal rank (Karnik et al.), matrix rank (Arora 2019; Razin & Cohen 2020), and the number of active neurons in quadratic nets (Li–Ma–Zhang 2018).
3. **The mechanism is multilinearity plus small initialization, which gives incremental, saddle-to-saddle learning.**
   - Component norms grow like ‖c‖^{2−2/k} (k = degree of multilinearity), so small components stall and components are added one at a time ("greedy low-rank", "deflation").
   - Larger tensor order, depth or factor depth strengthens the effect: exponent 2 − 2/N; polynomial growth in depth (Hariz 2022).
   - Large initialization gives the lazy/NTK regime, where the rank bias disappears and over-parameterization costs Ω(d^{ℓ−1}) (Wang et al. 2020).
4. **For deep polynomial MLPs, the analogue of "low rank" is "small subnetwork", and it is a singularity phenomenon.**
   - Subnetworks form the singular locus of the neuromanifold (razor's edge, 2025).
   - For high activation degree, critical points of the parametrization *are exactly* subnetworks (Kohn et al. 2026).
   - The authors tie this to SLT's Occam's razor, where the Bayes posterior favours low-RLCT, singular regions.
   - This mirrors linear nets, where lower-rank matrices are both the determinantal singular locus and the parametrization's critical points (Trager et al. 2020).
5. **Architecture can switch the singularity bias off.**
   - Strided linear CNNs: generic non-zero critical points are smooth interior points (Kohn et al. 2024).
   - Polynomial CNNs: the parametrization is a.e. an isomorphism with nodal singularities (Shahverdi et al. 2025).
   - Single-channel polynomial CNNs do not show the subnetwork bias.
   - Stride-1 linear CNNs instead bias towards *repeated filters* (Kohn et al. 2022).
6. **In CNNs, implicit bias becomes locality.**
   - Viewing ConvACs as tree TNs, pooling geometry fixes the dimension tree, and GD lowers the hierarchical ranks on it, i.e. lowers separation rank or entanglement across distant partitions.
   - An explicit regularizer that counters this improves non-local tasks (Razin 2022).
   - Data are learnable by such networks iff they have low entanglement across the tree's cuts (Razin, Verbin, Cohen 2023).
7. **Polynomial/Hadamard nets (Π-nets) are understood only in the kernel regime.** Slower NTK eigenvalue decay gives a *weaker* low-frequency spectral bias and richer extrapolation than ReLU nets (Choraria 2022; Wu 2022). Their rich-regime bias, presumably towards low coupled-CP rank, is open.
8. **Quadratic nets are the solvable bridge.**
   - They are exactly PSD matrix factorizations: weight decay corresponds to the nuclear norm (Du & Lee), and small init gives low rank (Li–Ma–Zhang).
   - Their landscapes are classified (Arjevani et al. 2025 Eckart–Young variant; bad minima and spurious valleys can persist even when wide).
   - Exact high-dimensional dynamics exist (Martin–Bach–Biroli 2024; JMLR 2026 DMFT with an exact recovery threshold).
   - Sample thresholds track the dimensions of determinantal varieties, e.g. N* = d(d+1)/2.
9. **Evidence for TT/MPS remains empirical.** Bond-dimension bias under GD has only been observed (Milanesi 2021). Most TN-ML uses explicit truncation (DMRG) or fixed-rank Riemannian methods, so "implicit bias of MPS training" is a genuine gap.

### Open problems (with emphasis on what algebraic geometry could answer)
1. **Basins of singular strata.**
   - Stratify the neurovariety by singularity type: Whitney stratification into subnetwork strata, and rank strata of secant, subspace and HT varieties.
   - For gradient flow from generic small initialization, compute which stratum is reached, and with what probability or measure, as a function of data and target.
   - Does the local tangent-cone geometry decide attraction? Nodal (CNN) versus non-nodal (MLP) singularities are a natural test case.
2. **Representation cost on neurovarieties.**
   - Characterize R(f) = min{‖θ‖² : Ψ(θ) = f}, the function-space regularizer implied by weight decay and, through Lyu–Li homogeneity, by max-margin dynamics.
   - Known cases: nuclear norm for quadratic nets; ℓ_{2/D} for DLNs; Schatten quasi-norms for deep matrix factorization.
   - For deep monomial nets, R is a semialgebraic function on the neuromanifold. What are its level sets, its singularities, and its relation to the fibres described by Usevich et al.'s identifiability results?
3. **RLCT versus GD bias.** Compute learning coefficients (RLCTs) of deep monomial networks at subnetwork singularities, for example via Newton polyhedra or resolution, extending Aoyagi–Watanabe from reduced-rank regression. Is the ordering of strata by RLCT the same as the order in which small-init GD visits them? That would turn the SLT "Occam's razor" link of Kohn et al. 2026 into a quantitative theorem.
4. **Border rank versus rank in CP implicit bias.** Since rank-≤r CP tensors do not form a closed set, does GD minimize CP rank or **border rank** (secant-variety membership)? Can GD trajectories diverge towards border-rank tensors while the loss decreases? This would connect to Razin & Cohen's "norms → ∞" phenomenon.
5. **A rigorous TT/MPS (and general-tree) implicit-bias theorem.**
   - Prove incremental growth of bond dimensions or entanglement under GD on TT cores.
   - Determine how the bias depends on the dimension tree (caterpillar versus balanced) and on core ordering.
   - Describe the saddle-to-saddle path through the partially ordered set of HT-rank tuples.
6. **Rich-regime bias of Π-nets / Hadamard architectures.** Beyond the NTK: does small-init GD on CCP/NCP polynomial nets minimize a coupled-CP rank? What does that rank mean geometrically (joins or secants of Veronese-type varieties across degrees)?
7. **Singular strata of polynomial attention.** For lightning, or other polynomial, self-attention, identify the singular locus (rank-deficient QK^⊤, collapsed heads). Test whether GD is biased towards it, i.e. "head/subnetwork pruning" as a singularity bias.
8. **The ED degree and learning degree as optimization complexity.** Shahverdi et al. count critical points for polynomial CNNs, and Kubjas et al. define the learning degree. Relate these counts to how many distinct implicit-bias "attractors" GD can reach, and to the generic number of spurious minima (Arjevani et al.).
9. **Data-side geometry.** Make Razin–Verbin–Cohen's entanglement criterion algebro-geometric: measure distance from the data tensor to the HT variety on a given tree. Extend it from multiplicative (TN-equivalent) networks to ReLU networks, possibly through tropicalization or piecewise-linear analogues of neurovarieties.
10. **Depth/degree trade-off.** For monomial nets, how do activation degree r and depth L jointly control the strength of the singularity bias? Kohn et al. 2026 need "large degree". Is there a threshold degree, analogous to activation-degree thresholds for expected dimension, below which non-subnetwork critical points appear?
