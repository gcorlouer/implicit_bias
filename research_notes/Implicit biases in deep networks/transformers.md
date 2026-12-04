# Implicit biases of gradient-based training in transformers and attention models (theory + controlled empirics, incl. next-token prediction)

**Verification legend (read first).**
- **[V]**: I checked the title, authors, arXiv ID and venue in this session against search results (arXiv listing, proceedings, OpenReview/mlanthology, ACL Anthology or JMLR pages). Links point to those pages.
- **[V-id]**: I checked only the title and arXiv ID in this session. Authors and/or venue come from prior knowledge.
- **[R]**: Details are recalled from prior knowledge with high confidence but were **not re-verified** in this session. The web-search budget for the run ran out, and `arxiv.org`, `web3.arxiv.org` and `proceedings.mlr.press` are blocked in this sandbox. **Spot-check the arXiv ID and venue of every [R] item before final citation.**
- Formulas are written in shared notation (ours). They are faithful reconstructions of each paper's main statement but do not copy its exact theorem. Where I state only a qualitative claim, I could not re-check the exact constants or conditions.

**Corrections to the author lists in the brief (verified):**
- "Sheen, Siegel, Ma" is actually **Heejune Sheen, Siyu Chen, Tianhao Wang, Harrison H. Zhou** (arXiv:2403.08699).
- "Julistiono, Tarzanagh, Azizi" is actually **Addison Kristanto Julistiono, Davoud Ataee Tarzanagh, Navid Azizan**, published in JMLR vol. 27 (2026).
- "Zhao, Behnia, Vakilian?" is correct: **Yize Zhao, Tina Behnia, Vala Vakilian, Christos Thrampoulidis**, COLM 2024.
- The Kunstner et al. author order is **Kunstner, Yadav, Milligan, Schmidt, Bietti**.
- The Vasudeva et al. low-sensitivity paper was published at **ICLR 2025** under a new title: "Transformers Learn Low Sensitivity Functions: Investigations and Implications".
- "Transformers as SVMs" has a verified venue only as a **NeurIPS 2023 workshop (M3L)** paper.
- Fan–Schmidt–Thrampoulidis v1 was titled "Implicit Bias of SignGD and Adam on Multiclass Separable Data". The final version, at **NeurIPS 2025**, is "Implicit Bias of Spectral Descent and Muon on Multiclass Separable Data".

---

## 1. Attention as max-margin token selection (one-layer softmax attention; parameterization- and optimizer-dependent norms)

### Takeaway
Take a single softmax-attention layer trained by gradient descent (GD) with a decreasing (logistic or exponential) loss on token-separable data. The key–query parameters diverge in norm and converge in direction to the solution of a hard-margin "attention SVM" (Att-SVM). That solution separates the selected ("optimal" or "locally optimal") token of each sequence from the other tokens, so softmax attention saturates to hard, sparse token selection.

Which norm the SVM minimizes is set by the parameterization and the optimizer:
- Frobenius norm for a combined matrix W.
- Nuclear norm for a factorized product W_K W_Qᵀ.
- ℓ_p norm under ℓ_p mirror descent.
- By the general steepest-descent results in §6, presumably ℓ∞ or spectral norm for sign/Adam or Muon. For attention this extension is not proven.

Most guarantees are local, for one layer, and use a fixed or linear head. Global convergence and rates need strong data geometry, such as nearly orthogonal tokens or overparameterization that makes the SVM feasible.

### Cited Findings

**Common setup (notation ours).** Each example has tokens X_i ∈ ℝ^{T×d} (rows x_{it}), a query or "comparison" token z_i, a label Y_i ∈ {±1} and a head v. The model is f(X_i) = vᵀ X_iᵀ 𝕊(X_i W z_i), where 𝕊 is the softmax. The prompt-tuning special case replaces W z_i with a trainable vector p, giving 𝕊(X_i p). The loss is L(W) = (1/n) Σ_i ℓ(Y_i f(X_i)) with ℓ strictly decreasing, e.g. ℓ(u) = log(1 + e^{−u}). Each token gets a score γ_{it} = Y_i vᵀ x_{it}, and the optimal token is α_i = argmax_t γ_{it}.

**Att-SVM (Frobenius):**
W^mm = argmin_W ‖W‖_F  s.t.  (x_{iα_i} − x_{it})ᵀ W z_i ≥ 1  for all t ≠ α_i, i ∈ [n].

- **Tarzanagh, Li, Zhang, Oymak (2023), "Max-Margin Token Selection in Attention Mechanism," NeurIPS 2023, arXiv:2306.13596.** Title and ID [V-id]. Authors as given in the brief and the NeurIPS venue are [R]. The abstract states that running GD on p, or equivalently W, converges in direction to a max-margin solution that separates locally optimal tokens from non-optimal ones — [arXiv PDF](https://arxiv.org/pdf/2306.13596).
  - **Precise content [R]:**
    - (i) Regularization path: p_R = argmin_{‖p‖≤R} L(p) satisfies p_R/R → p^mm/‖p^mm‖ as R → ∞. Here p^mm solves min ‖p‖ s.t. pᵀ(x_{iα_i} − x_{it}) ≥ 1.
    - (ii) GD with a small step size, started in a cone around a locally optimal SVM direction, has ‖p(t)‖ → ∞ and p(t)/‖p(t)‖ → p^mm/‖p^mm‖. "Locally optimal" tokens are defined through their SVM support-token neighbours, so the result is local, not global.
    - (iii) When the head v and p are trained jointly, v tends to a max-margin classifier on the selected tokens and p tends to Att-SVM.
    - (iv) Because the norm diverges, the softmax converges to a one-hot (hard) attention map.
  - **Assumptions:** one layer; a single query or prompt token; fixed or linear head; token-score separability; logistic-type loss; step-size conditions.
  - **Limitations:** convergence is local; only one token is selected in the limit, whereas real models often need soft mixing; no MLP, residual connections or LayerNorm; the norm diverges, so finite-time behaviour is not characterized.

- **Tarzanagh, Li, Thrampoulidis, Oymak (2023), "Transformers as Support Vector Machines," arXiv:2308.16898** (v3 Feb 2024). Published at a NeurIPS 2023 workshop (M3L); I verified no main-track venue [V] — [arXiv](https://arxiv.org/abs/2308.16898v3), [mlanthology](https://mlanthology.org/neuripsw/2023/tarzanagh2023neuripsw-transformers).
  - The paper establishes "a formal equivalence between the optimization geometry of self-attention and a hard-margin SVM problem". The SVM separates optimal from non-optimal tokens using linear constraints on outer products of token pairs (x_{iα_i} − x_{it}) z_iᵀ.
  - **Parameterization dependence:**
    - Training the factorized pair (K, Q) with vanishing regularization converges in direction to an SVM solution that minimizes the **nuclear norm** of W = KQᵀ: min ‖W‖_* subject to the same margin constraints.
    - Parameterizing directly by W gives the **Frobenius-norm** SVM.
  - The paper proves local and global directional convergence of GD under geometric conditions. It also shows that **"over-parameterization catalyzes global convergence by ensuring the feasibility of the SVM problem."**
  - It gives a "more general SVM equivalence" that predicts the implicit bias of attention with nonlinear heads or MLPs. As I recall it [R], the generalized form selects a *set* of tokens per sequence: max-margin separation from the rest, plus a finite component that mixes within the set.

- **Sheen, Chen, Wang, Zhou (2024), "Implicit Regularization of Gradient Flow on One-Layer Softmax Attention," arXiv:2403.08699.** Has an ICLR 2024 workshop listing; I verified no main-track venue [V] — [arXiv](https://arxiv.org/abs/2403.08699v1), [ICLR'24 listing](https://iclr.cc/virtual/2024/23412).
  - Setting: gradient flow (GF) on the **exponential loss** for binary classification with one-layer softmax attention whose **key and query matrices are trained separately**.
  - Under a separability assumption, "gradient flow that reaches minimal loss also implicitly minimizes the nuclear norm of the product of the key and query matrices." The limit is described as an SVM over the attention weights: min ‖W_K W_Qᵀ‖_* subject to the token-margin constraints.
  - Proof technique: the diagonal case uses a reparameterization and approximate KKT conditions. The extension to general weights assumes the singular spaces are **aligned with the data at initialization**.
  - The paper explicitly contrasts its result with the combined-matrix case, which gives Frobenius regularization.
  - **Limitation:** the alignment-at-initialization condition is strong, and the result is asymptotic: it holds for flows that reach minimal loss.

- **Vasudeva, Deora, Thrampoulidis (2024/2025), "Implicit Bias and Fast Convergence Rates for Self-attention," arXiv:2402.05738, TMLR 2025** [V] — [arXiv](https://arxiv.org/abs/2402.05738v1), [TMLR/mlanthology](https://mlanthology.org/tmlr/2025/vasudeva2025tmlr-implicit).
  - Earlier work showed only local convergence. This paper identifies data settings where convergence to the max-margin solution is **global**.
  - It gives the **first finite-time rates** of directional convergence to W^mm.
  - It analyses **normalized GD and Polyak step size**, showing that adaptive step sizes speed up convergence.
  - It quantifies how fast attention sparsifies; a secondary summary describes the rate as exponential.
  - It removes the restriction to a fixed linear decoder.
  - Julistiono et al. note that this polynomial rate relies on a near-orthogonality-of-tokens assumption ([JMLR'26 paper, arXiv HTML](https://arxiv.org/html/2410.14581)).

- **Julistiono, Tarzanagh, Azizan (2024/2026), "Optimizing Attention with Mirror Descent: Generalized Max-Margin Token Selection," arXiv:2410.14581, JMLR vol. 27 (2026)** [V]. It also has a NeurIPS 2024 listing, likely a workshop given the ID range — [arXiv](https://arxiv.org/abs/2410.14581v1), [JMLR](https://jmlr.org/papers/v27/25-0549.html), [NeurIPS'24 listing](https://neurips.cc/virtual/2024/103447).
  - Algorithm: ℓ_p-AttGD, i.e. mirror descent with an ℓ_p-norm potential (presumably ψ(W) = (1/p)‖W‖_p^p entrywise [R]).
  - It "converge[s] in direction to a generalized hard-margin SVM with an ℓ_p-norm objective": min ‖W‖_p subject to the Att-SVM constraints.
  - The rate is **logarithmic**, so slower than the polynomial rate above, but it covers standard GD and mirror descent and does **not** need near-orthogonal tokens.
  - The paper gives conditions under which the key–query matrix and the decoder, optimized jointly, each reach their own SVM solution.
  - Empirically, mirror descent generalizes better and selects optimal tokens better than GD.
  - The paper states that extensions to multi-head and **multi-layer** attention "remain an important direction for future work".

- **Deora, Ghaderi, Taheri, Thrampoulidis (2023/2024), "On the Optimization and Generalization of Multi-head Attention," arXiv:2310.12680, TMLR 04/2024** [V]. It also appears in the ICLR 2025 journal track; v1 was an ICML 2023 workshop paper titled "On the Training and Generalization Dynamics of Multi-head Attention" — [arXiv](https://arxiv.org/abs/2310.12680v1), [TMLR](https://mlanthology.org/tmlr/2024/deora2024tmlr-optimization).
  - It gives finite-time optimization and generalization bounds for GD on single-layer **multi-head** self-attention with finitely many heads, under a realizability condition. More heads relax the conditions; the bounds use stability-style arguments [R for the technique].
  - v2 (October 2024) fixed a mistake in the Hessian upper bound in Proposition 5.
  - **Note:** this is a convergence and generalization analysis, not a max-margin characterization of multi-head attention.

- **Li, Huang, Ildiz, Rawat, Oymak (2024), "Mechanics of Next Token Prediction with Self-Attention," AISTATS 2024, PMLR 238:685–693, arXiv:2403.08081** [V] — [PMLR](https://proceedings.mlr.press/v238/li24f.html), [arXiv](https://arxiv.org/abs/2403.08081v1).
  - GD on one self-attention layer for next-token prediction (NTP) implements **(1) hard retrieval**: attention selects the high-priority input tokens relative to the last token. It then implements **(2) soft composition**: a convex mixture of the selected tokens determines the next token.
  - "Priority" comes from the **strongly connected components (SCCs) of a token-priority graph** built from the training data.
  - **Formal shape [R]:** W_t ≈ W^fin + ‖W_t‖·W^svm/‖W^svm‖. W^svm solves a graph-SVM: margin ≥ 1 between tokens in different SCCs, ordered by priority, and **equality** (zero margin) within an SCC. W^fin is a finite component restricted to the within-SCC subspace.
  - This is the NTP analogue of the "generalized SVM" in Tarzanagh et al.

- **Huang, Liang, Yang (2025), "How Transformers Learn Regular Language Recognition: A Theoretical Study on Training Dynamics and Implicit Bias," ICML 2025, PMLR 267, arXiv:2505.00926** [V] — [arXiv](https://arxiv.org/abs/2505.00926v3), [PMLR](https://proceedings.mlr.press/v267/huang25s.html).
  - Model: one-layer transformer (attention plus linear layer) trained by GD on the **"even pairs"** and **"parity check"** tasks.
  - Training has two phases. First the attention layer grows quickly. Then it stabilizes while the **linear layer's direction converges to a max-margin separator**.
  - The loss decreases at a rate of O(1/t).

- **General non-homogeneous margin result (relevant for extending §1 to deep transformers).** "Implicit Bias of Gradient Descent for Non-Homogeneous Deep Networks," arXiv:2502.16075 [V-id] — [arXiv PDF](https://arxiv.org/pdf/2502.16075).
  - Under exponential loss, GD iterates on non-homogeneous deep networks converge in direction, and the limit satisfies the KKT conditions of a margin-maximization problem.
  - Authors and venue are not verified; I recall Cai, Zhou, Wu, Mei, Lindsey, Bartlett, ICML 2025 [R].
  - **Relevance:** softmax attention, LayerNorm and biases make transformers non-homogeneous, which is why the classical homogeneous-network results of Lyu & Li and Ji & Telgarsky do not apply directly.

### Inferences
- The attention SVM is the token-level counterpart of the Soudry et al. (2018) max-margin bias. The "features" are outer products of token differences with the query, (x_{iα} − x_{it}) z_iᵀ, so implicit bias acts on *which tokens are retrieved*, not only on the decision boundary. The norm diverges, so finite-time attention maps are soft, but they sharpen toward one-hot along a max-margin direction.
- The norm hierarchy matches classical linear/factorized results:
  - combined W → Frobenius (Gunasekar–Soudry style);
  - factorized W_K W_Qᵀ → nuclear norm, a low-rank bias like deep matrix factorization;
  - ℓ_p mirror descent → ℓ_p.

  It is therefore plausible, though unproven for attention, that sign-GD/Adam would give an entrywise-ℓ∞ Att-SVM and Muon a spectral-norm Att-SVM (see §6 for the linear-classifier versions).
- The "hard retrieval + soft composition" decomposition (Li et al. 2024; generalized SVM in Tarzanagh et al.) is the attention version of Thrampoulidis's NTP decomposition in §2: a max-margin component on what must be separated, plus a finite component on what must be mixed.
- **Alignment and interpretability relevance:** under these biases, attention patterns found after long training are predicted to be sparse, margin-maximizing and (when factorized) low-rank. This supports the "sparse attention heads" picture used in circuit analysis. Because convergence is local, *which* tokens get selected can depend on initialization (several locally optimal SVM solutions).

### Gaps
- **Multi-layer and residual extensions (2025–2026).** I found **no verified 2025–2026 paper** that proves max-margin token selection for multi-layer attention with residual streams. Julistiono et al. (JMLR 2026) list it as open. My extended search on this was blocked by the search-budget limit, so a 2026 paper could exist that I could not confirm.
- **Multi-head max-margin characterization.** Deora et al. give optimization and generalization guarantees but no multi-head SVM. A result on how heads split the margin constraints was not found.
- **Adam or Muon on attention specifically.** I could not search for or verify an attention-specific ℓ∞- or spectral-norm Att-SVM result.
- **Related works I could not verify** (do not cite without checking): Ildiz, Huang, Li, Rawat, Oymak 2024 ("From Self-Attention to Markov Models," ICML 2024, arXiv:2402.13512) [R]; Magen et al. 2024 (benign overfitting in single-head attention, arXiv:2410.07746) [R, low confidence on ID]; Marion, Berthier, Biau, Boyer (single-location regression, ICLR 2025, arXiv:2410.01537) [R].
- Venue of Sheen et al. beyond the ICLR 2024 workshop: not verified.

---

## 2. Next-token prediction (NTP): implicit geometry of logits and representations, collapse, linear representations, softmax bottleneck

### Takeaway
NTP is soft-label classification. Each distinct context has an empirical next-token distribution over a sparse support. Under overparameterization, GD on cross-entropy drives the logits to decompose into two parts:
- a **finite component**, which matches the log-odds of the empirical conditional probabilities *within* each context's support;
- a **diverging max-margin component**, which separates in-support tokens from out-of-support tokens, with zero margin among in-support tokens.

When embeddings and unembeddings are both trained (factorized logits), the diverging part is low-rank (nuclear-norm-like) and depends **only on the sparsity pattern** of the context–token co-occurrence matrix. This gives a mechanism for "subspace collapse" of contexts with the same next-token support, and for linear, near-orthogonal concept representations.

### Cited Findings
- **Thrampoulidis (2024), "Implicit Optimization Bias of Next-Token Prediction in Linear Models," arXiv:2402.18551** [V-id: title and ID; sole authorship and NeurIPS 2024 venue are R] — [arXiv PDF](https://arxiv.org/pdf/2402.18551).
  - **Setup [R, reconstructed]:**
    - m distinct contexts with fixed embeddings h_j ∈ ℝ^d and empirical frequencies π_j.
    - Next-token distribution p̂_j over vocabulary V with support S_j.
    - Logits W h_j with W ∈ ℝ^{|V|×d}.
    - Cross-entropy loss CE(W) = Σ_j π_j Σ_{z∈S_j} p̂_{j,z} log(1/𝕊_z(W h_j)) ≥ empirical conditional entropy H.
  - **NTP-compatibility:** there exists W such that (e_z − e_{z′})ᵀ W h_j = log(p̂_{j,z}/p̂_{j,z′}) for all z, z′ ∈ S_j.
  - **NTP-separability:** there exists W such that (e_z − e_{z′})ᵀ W h_j = 0 for z, z′ ∈ S_j, and (e_z − e_v)ᵀ W h_j ≥ 1 for z ∈ S_j, v ∉ S_j.
  - **Result:** when both conditions hold (e.g. d ≥ m), inf CE = H is not attained. GD satisfies ‖W_k‖ → ∞ and W_k/‖W_k‖ → W^mm/‖W^mm‖, where W^mm is the minimum-‖·‖_F solution of the NTP-SVM: the separability constraints with margin 1 and equalities within supports.
  - The projection of W_k onto the "in-support difference" subspace F = span{(e_z − e_{z′}) h_jᵀ : z, z′ ∈ S_j} converges to the unique **finite** W^⋆ ∈ F that satisfies log-odds matching. So W_k ≈ W^⋆ + ‖W_k‖·Ŵ^mm.
  - **Limitations:** linear (fixed-feature) model; distinct-context abstraction; no tied embeddings; asymptotic.
- **Zhao, Behnia, Vakilian, Thrampoulidis (2024), "Implicit Geometry of Next-token Prediction: From Language Sparsity Patterns to Model Representations," COLM 2024, arXiv:2408.15417** (revised Feb 2025) [V] — [arXiv](https://arxiv.org/abs/2408.15417), [dblp](https://dblp.uni-trier.de/rec/journals/corr/abs-2408-15417.html).
  - NTP is framed as soft-label classification over sparse probabilistic label vectors, with an analytical approximation that "allows unrestricted generation of context embeddings" (an unconstrained-features model).
  - **Main claim:** "NTP implicitly favors learning logits with a sparse plus low-rank structure." The sparse component captures context–word co-occurrence frequencies. The orthogonal low-rank component, which dominates as training progresses, "depends solely on the sparsity pattern of the co-occurrence matrix."
  - **"Subspace-collapse":** representations of contexts followed by the same set of next tokens collapse when projected onto an appropriate subspace.
  - Validated on synthetic and small real datasets.
  - [R] With factorized logits L = W H and small ridge, the low-rank part solves a nuclear-norm SVM on the support pattern. This is the NTP counterpart of nuclear-norm Att-SVM.
- **Zhao & Thrampoulidis (2025), "Geometry of Semantics in Next-Token Prediction," arXiv:2505.08348** [V-id]. NTP implicitly guides models to factor a **centered support matrix** (context-to-next-token co-occurrence patterns) through its SVD — [arXiv](https://arxiv.org/abs/2505.08348v2). Venue not verified.
- **Wu & Papyan (2024), "Linguistic Collapse: Neural Collapse in (Large) Language Models," NeurIPS 2024, arXiv:2405.17767** [V] — [arXiv](https://arxiv.org/abs/2405.17767v1), [NeurIPS](https://neurips.cc/virtual/2024/poster/95936).
  - Causal LMs of about 3.4M–205M parameters trained on TinyStories.
  - Neural-collapse properties that emerge with scale and regularization track generalization, with some link that holds independently of scale.
  - The authors stress that LM training violates the usual neural-collapse conditions: imbalanced classes, vocabulary larger than embedding dimension, and few epochs.
- **Jiang, Rajendran, Ravikumar, Aragam, Veitch (2024), "On the Origins of Linear Representations in Large Language Models," ICML 2024 (PMLR 235), arXiv:2403.03867** [V] — [arXiv](https://arxiv.org/abs/2403.03867v1), [PMLR](https://proceedings.mlr.press/v235/jiang24d.html).
  - Uses a latent (binary-concept) variable model of next-token generation.
  - "Linearity arises as a consequence of the loss function and the implicit bias of gradient descent." Two routes:
    - (1) **log-odds matching** gives linear structure;
    - (2) when log-odds matching fails, **GD's implicit bias still yields linear structure**.
  - The implicit bias gives Euclidean structure a privileged status, so independent concepts are represented **almost orthogonally**.
  - Some predictions are checked on LLaMA-2.
- **Softmax bottleneck [R]:** Yang, Dai, Salakhutdinov, Cohen, "Breaking the Softmax Bottleneck: A High-Rank RNN Language Model," ICLR 2018, arXiv:1711.03953 ([arXiv](https://arxiv.org/abs/1711.03953)). The log-probability matrix of a softmax LM with hidden dimension d has rank ≤ d + 1, which limits expressible conditional distributions when the true log-probability matrix has high rank.
  - **Interaction with NTP implicit bias (inference):** Zhao et al.'s low-rank, support-only component is exactly what fits inside the bottleneck. Exact log-odds matching (the finite component) may need rank beyond d, so in the underparameterized regime NTP-compatibility fails and the decomposition breaks.

### Inferences
- **Unified picture:** in all of §1 and §2, GD with softmax cross-entropy splits parameters into a *finite* part fitting the *ratios* of what must be mixed (log-odds within support, or within-SCC attention) and a *diverging* max-margin part separating what must be excluded. For language this predicts that late-training geometry is dominated by the **support pattern** (which tokens can follow), not by the frequencies. Zhao et al. make this explicit.
- This gives a mechanistic route to (a) neural-collapse-like clustering of contexts with identical next-token sets and (b) linear, near-orthogonal concept directions (Jiang et al.). Both are central assumptions of linear-probe and steering methods in interpretability and alignment.
- The theory assumes NTP-separability (overparameterization relative to the number of distinct contexts). Real LLMs are trained for about one epoch over enormous numbers of distinct contexts, so the asymptotic margin regime is probably reached only partially. Wu & Papyan's observation that collapse tracks scale and regularization is consistent with that.

### Gaps
- No verified result yet covers NTP implicit bias with **jointly trained attention plus embeddings** in multi-layer transformers. Li et al. (AISTATS 2024) is the closest, for one layer.
- I could not verify any theoretical treatment of NTP implicit bias with **tied embeddings** or in the **one-epoch (online)** regime.
- Softmax-bottleneck follow-ups (e.g. Godey, de la Clergerie, Sagot 2024, arXiv:2404.07647, LM saturation [R]) are not verified.
- Venue of Zhao & Thrampoulidis 2025 is unknown.

---

## 3. Simplicity, low-sensitivity and low-degree biases of transformers

### Takeaway
Several independent lines of evidence say transformers are biased toward functions of **low average sensitivity, low Fourier degree, and low-order input statistics**:
- low sensitivity, both at random initialization and after training;
- in out-of-distribution "unseen" regions, the minimum-degree interpolator;
- low-order statistics learned before high-order ones during training.

Hahn & Rofin give a loss-landscape mechanism: high-sensitivity functions are realizable only at sharp, isolated minima. This explains PARITY-style failures without appealing to expressivity.

### Cited Findings
- **Bhattamishra, Patel, Kanade, Blunsom (2023), "Simplicity Bias in Transformers and their Ability to Learn Sparse Boolean Functions," ACL 2023, arXiv:2211.12316** [V-id via DOI link; venue R] — [DOI/arXiv](https://www.doi.org/10.48550/arXiv.2211.12316). Content [R]:
  - (i) Randomly initialized transformers are biased toward **low-sensitivity** Boolean functions, more so than LSTMs (a parameter–function-map prior).
  - (ii) Trained transformers generalize well on **sparse parities** and other low-sensitivity Boolean functions, even with noisy labels, and do better than LSTMs there.
  - (iii) Transformers struggle with high-sensitivity functions such as full PARITY, where LSTMs succeed.
- **Hahn & Rofin (2024), "Why are Sensitive Functions Hard for Transformers?," ACL 2024 (long, pp. 14973–15008), Best Paper Award, arXiv:2402.09963** [V] — [ACL Anthology](https://aclanthology.org/2024.acl-long.800), [arXiv](https://arxiv.org/abs/2402.09963).
  - Input-space sensitivity constrains the loss landscape. "Transformers whose output is sensitive to many parts of the input string inhabit isolated points in parameter space, leading to a low-sensitivity bias in generalization."
  - Minima that interpolate sensitive functions are very sharp. Small parameter perturbations give much less sensitive functions on long inputs.
  - Expressivity bounds cannot explain the difficulty, since recurrent models learn such functions easily.
  - **[R, paraphrase of the theorem]:** in a transformer with LayerNorm, average sensitivity per input length, as_n(f)/n, is bounded in terms of parameter norms and LayerNorm amplification. Fitting PARITY (sensitivity n) therefore forces large weights or blow-up and sharpness that grows with n.
  - **Assumptions:** standard transformer with LayerNorm; Boolean or discrete inputs.
  - **Limitations:** this is a landscape argument (which minima exist and how sharp they are), not a dynamical proof that GD avoids them. Chain-of-thought or scratchpads can circumvent it.
- **Vasudeva, Fu, Zhou, Kau, Huang, Sharan (2024/2025), "Simplicity Bias of Transformers to Learn Low Sensitivity Functions," arXiv:2403.06925.** Published at **ICLR 2025** as "Transformers Learn Low Sensitivity Functions: Investigations and Implications" [V] — [ar5iv](https://ar5iv.labs.arxiv.org/html/2403.06925), [ICLR 2025 PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/0a0eba34ab2ff40ca2d2843324dcc4ab-Paper-Conference.pdf).
  - Sensitivity to random input perturbations is proposed as a **unified simplicity metric** that explains simplicity and spectral bias across modalities.
  - Transformers have lower sensitivity than LSTMs, MLPs and CNNs on vision and language tasks.
  - Low sensitivity correlates with robustness and **flatter minima**.
  - **Sensitivity regularization** is proposed as an intervention to improve robustness.
- **Abbe, Bengio, Lotfi, Rizk (2023), "Generalization on the Unseen, Logic Reasoning and Degree Curriculum," ICML 2023 (PMLR 202:31–60), Outstanding Paper; extended version in JMLR 25 (2024); arXiv:2301.13105** [V] — [PMLR](https://proceedings.mlr.press/v202/abbe23a.html), [JMLR](https://jmlr.org/papers/v25/24-0220.html), [ICML oral page](https://icml.cc/virtual/2023/oral/25520).
  - **Setting, "generalization on the unseen" (GOTU):** train on part of the Boolean cube (e.g. some coordinates frozen) and test on the unseen part.
  - **Claim:** for random-features models, diagonal linear networks and (empirically) Transformers and MLPs trained by (S)GD, a **min-degree interpolator** is learned on the unseen region. This is an interpolator of the training data "that has minimal Fourier mass on the higher degree basis elements": among interpolators f = Σ_S f̂(S) χ_S, it puts as little mass as possible on high |S|.
  - Proofs cover the simpler models (random features, diagonal linear nets); evidence for transformers is empirical [scope of proofs R].
  - Proposes **Degree-Curriculum**, which learns monomials more efficiently by growing their supports step by step.
- **Rende, Gerace, Laio, Goldt (2024), "A distributional simplicity bias in the learning dynamics of transformers," NeurIPS 2024, arXiv:2410.19637** [V] — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ae6c81a39079ddeb88b034b6ef18c7fe-Abstract.html), [arXiv](https://arxiv.org/abs/2410.19637v2).
  - Transformers trained with masked language modelling (BERT-style) learn **many-body token interactions sequentially**: error on low-degree interactions saturates while higher-degree ones are still being learned.
  - Method: build **"clones"** of natural-language datasets that preserve token interactions up to a chosen order, then measure test loss on each clone during training.
  - The NeurIPS poster page uses the shorter title "A simplicity bias in the learning dynamics of transformers".
- **Belrose, Pope, Quirke, Mallen, Fern (2024), "Neural Networks Learn Statistics of Increasing Complexity," ICML 2024 (PMLR 235:3382–3409), arXiv:2402.04362** [V] — [PMLR](https://proceedings.mlr.press/v235/belrose24a.html), [arXiv](https://arxiv.org/abs/2402.04362).
  - Evidence for the **distributional simplicity bias** (low-order statistics learned before higher-order ones).
  - Early in training, networks perform well on **maximum-entropy distributions matching the training set's low-order statistics**, then lose that ability.
  - The result extends to discrete domains and LLMs; [R] Pythia checkpoints match unigram and then bigram statistics early.
- **Zhou, Bradley, Littwin, Razin, Saremi, Susskind, Bengio, Nakkiran (2023/2024), "What Algorithms can Transformers Learn? A Study in Length Generalization," ICLR 2024, arXiv:2310.16028** [R] — [arXiv](https://arxiv.org/abs/2310.16028).
  - **RASP-L conjecture:** transformers tend to length-generalize on a task iff it has a **short RASP-L program** that works for all lengths.
  - It is a simplicity prior over programs rather than over functions. It is empirical and conjectural, with no proof of GD dynamics.

### Inferences
- Three notions of "simple" recur: average sensitivity (Boolean influence), Fourier degree, and order of statistical interactions. For Boolean functions, average sensitivity equals Σ_S |S| f̂(S)², the degree-weighted Fourier mass. Low sensitivity and low degree are therefore closely related, and the min-degree interpolator of Abbe et al. is a sensitivity-minimizing extrapolation.
- **Alignment relevance:** the GOTU and min-degree results describe *what a trained model does off the training support*. That is the core of goal and specification misgeneralization: a model trained on a frozen-coordinate subset prefers the lowest-degree consistent rule, which may differ from the intended rule.
- Sharpness-based (Hahn & Rofin) and dynamics-based (Rende; Belrose) accounts complement each other. The first says which solutions are reachable or stable, the second says in which order they are acquired. Neither is a full GD-trajectory proof for multi-layer softmax transformers.

### Gaps
- No verified proof shows that GD on a multi-layer softmax transformer converges to a min-degree or min-sensitivity interpolator. Abbe et al.'s transformer evidence is empirical.
- I could not verify the formal length-generalization framework of Huang, Yang, Bhattamishra, Sarrof, Krebs, Zhou, Nakkiran, Hahn ("A Formal Framework for Understanding Length Generalization in Transformers," ICLR 2025, arXiv:2410.02140) [R]. It proves length generalization for an idealized learner that minimizes a complexity regularizer over "limit transformers" and C-RASP.
- I could not verify the exact quantitative statement of the Hahn–Rofin theorem in this session.

---

## 4. Training dynamics: incremental rank, scan-and-snap, associative memories, induction heads, abrupt learning, rank collapse

### Takeaway
Transformer training is **stage-wise** and has a low-rank, sparse bias. From small initialization, weight updates grow in rank incrementally (saddle-to-saddle). Attention first sparsifies onto discriminative tokens and can "snap" in place. Gradient steps write outer-product associative memories. Induction heads form abruptly after plateaus, through interacting subcircuits whose timing depends on the data distribution. Separately, *pure* attention stacks have an architectural bias toward rank collapse, which residual connections counteract.

### Cited Findings
- **Boix-Adserà, Littwin, Abbe, Bengio, Susskind (2023), "Transformers learn through gradual rank increase," NeurIPS 2023, arXiv:2306.07042** [V] — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4d69c1c057a8bd570ba4a7b71aae8331-Abstract.html), [arXiv](https://arxiv.org/abs/2306.07042v1).
  - "The difference between trained and initial weights progressively increases in rank" (incremental learning).
  - Proved only under restrictive assumptions: **diagonal weight matrices and small initialization**. Experiments on vision and language transformers show the effect without those assumptions.
  - The authors raise links to LoRA as an open question.
- **Tian, Wang, Chen, Du (2023), "Scan and Snap: Understanding Training Dynamics and Token Composition in 1-layer Transformer," NeurIPS 2023, arXiv:2305.16380** [R] — [arXiv](https://arxiv.org/abs/2305.16380).
  - Model: one-layer transformer (self-attention plus decoder) trained on NTP, without positional encoding, under data assumptions.
  - Attention **"scans"**: it progressively concentrates on *distinct* key tokens, i.e. those that co-occur often with the query and rarely with other queries.
  - It then **"snaps"**: when the decoder learning rate is larger than the attention learning rate, the attention pattern freezes, fixing the token composition.
- **Tian, Wang, Zhang, Chen, Du (2023/2024), "JoMA: Demystifying Multilayer Transformers via JOint Dynamics of MLP and Attention," ICLR 2024, arXiv:2310.00535** [R] — [arXiv](https://arxiv.org/abs/2310.00535).
  - Integrates out self-attention to obtain joint MLP+attention dynamics.
  - Predicts attention that is **first sparse** (salient tokens), **then denser**, and hierarchical composition across layers.
- **Bietti, Cabannes, Bouchacourt, Jégou, Bottou (2023), "Birth of a Transformer: A Memory Viewpoint," NeurIPS 2023, arXiv:2306.00802** [R] — [arXiv](https://arxiv.org/abs/2306.00802).
  - Task: bigram plus in-context bigram (induction).
  - Weight matrices act as **associative memories** W ≈ Σ_{(i,j)} u_j v_iᵀ, and individual gradient steps write such outer products.
  - Global bigram statistics are learned fast. The induction mechanism is learned more slowly, in a "top-down" order: output memory, then second-layer key–query, then the first-layer previous-token head.
- **Olsson et al. (2022), "In-context Learning and Induction Heads," Transformer Circuits Thread, arXiv:2209.11895** [R] — [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).
  - A **phase change** early in training: a loss bump coincides with the formation of induction heads and a sharp rise in in-context learning ability.
  - Six lines of evidence, causal for small attention-only models and correlational for large ones.
- **Singh, Moskovitz, Hill, Chan, Saxe (2024), "What needs to go right for an induction head? A mechanistic study of in-context learning circuits and their formation," ICML 2024 (spotlight; PMLR 235:45637–45662), arXiv:2404.07129** [V] — [PMLR](https://proceedings.mlr.press/v235/singh24c.html), [arXiv](https://arxiv.org/abs/2404.07129).
  - Introduces an **optogenetics-inspired "clamping"** framework that modifies activations throughout training.
  - Induction heads are **diverse and additive**.
  - **Three interacting subcircuits** drive formation and produce the phase change. They also explain data-dependent properties such as when the phase change happens.
- **Reddy (2023/2024), "The mechanistic basis of data dependence and abrupt learning in an in-context classification task," ICLR 2024, arXiv:2312.03002** [R] — [arXiv](https://arxiv.org/abs/2312.03002).
  - Distributional properties of the data (burstiness, number of classes, Zipfian rank–frequency) determine the trade-off between in-context and in-weights learning.
  - Abrupt induction-head formation is reproduced by a minimal model. The **nested nonlinearities** of the multi-layer attention circuit produce a long plateau followed by a "cliff".
- **Dong, Cordonnier, Loukas (2021), "Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth," ICML 2021, arXiv:2103.03404** [R] — [arXiv](https://arxiv.org/abs/2103.03404).
  - Self-attention networks *without* skip connections and MLPs converge to a rank-1 output (all tokens identical) **doubly exponentially in depth**: the residual is bounded by roughly a constant times ‖res(X)‖^{3^L}.
  - Skip connections prevent this; MLPs slow it.
  - This is an **architectural** (initialization and forward-pass) bias, not an optimizer bias.
- **Related [R]:** Noci et al. (2022), "Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse," NeurIPS 2022, arXiv:2206.03126 ([arXiv](https://arxiv.org/abs/2206.03126)). Rank collapse at initialization makes query and key gradients vanish, which motivates depth-scaled residuals.
- **Stagewise development via singular learning theory (SLT).** "Loss Landscape Degeneracy and Stagewise Development in Transformers," arXiv:2402.02364 [V-id] — [arXiv HTML](https://arxiv.org/html/2402.02364v3). Authors (Hoogland, Wang, Farrugia-Roberts, Carroll, Wei, Murfet) and venue (TMLR 2025?) are [R]. It uses the local learning coefficient (LLC) to detect developmental stages, including induction-head formation, in small language and in-context-regression transformers.

### Inferences
- A common thread is **small-initialization incremental learning**. Boix-Adserà's rank increments, Bietti's ordered memory formation and Reddy/Singh's plateau-then-cliff are all transformer cases of the saddle-to-saddle dynamics known from deep linear nets and diagonal networks. The implicit bias is toward the **lowest-rank or simplest circuit that reduces loss next**.
- For alignment and interpretability, the dynamics predict that capabilities which need *composed* circuits (induction, multi-step retrieval) arrive abruptly and late, after simpler statistics (unigram, then bigram; see Belrose et al. in §3 and Edelman et al. below). This supports SLT/LLC-based "developmental interpretability" as a way to detect such transitions.

### Gaps
- **Not verified this session** (high relevance; check before citing):
  - Edelman, Edelman, Goel, Malach, Tsilivis, "The Evolution of Statistical Induction Heads: In-Context Learning Markov Chains," NeurIPS 2024, arXiv:2402.11004 [R]. Stages go uniform → unigram → bigram; the simpler unigram solution delays the bigram solution.
  - Nichani, Damian, Lee, "How Transformers Learn Causal Structure with Gradient Descent," ICML 2024, arXiv:2402.14735 [R].
  - Gopalani, Lubana, Hu, "Abrupt Learning in Transformers: A Case Study on Matrix Completion," NeurIPS 2024 [R, ID uncertain].
  - Zucchet et al. 2025 on fact-learning plateaus and the emergence of sparse attention [R, IDs uncertain].
  - Wortsman et al. 2023 (attention-logit growth instability, arXiv:2309.14322) [R].
  - Zhai et al. 2023 (attention entropy collapse, ICML 2023, arXiv:2303.06296) [R].
- I found no verified theorem giving incremental rank increase for full (non-diagonal) softmax attention.

---

## 5. In-context learning (ICL) as an implicit bias of trained linear and softmax transformers

### Takeaway
For **linear self-attention (LSA)** trained on in-context linear regression with Gaussian covariates, the global minimizer reached by GF implements **one step of preconditioned GD** on the in-context least-squares loss. The preconditioner is an explicitly computable function of the covariance and the context length.

Deeper LSA approximates multi-step preconditioned GD. Which *algorithm* emerges is an implicit-bias question governed by **task diversity** and training time:
- low diversity → memorizing or Bayes-optimal-for-the-training-prior solutions (dMMSE);
- high diversity → ridge-like solutions that generalize.

ICL can be **transient**, giving way to in-weights memorization. 2025 work explains this as a loss–complexity trade-off: Bayesian model selection with a simplicity prior, measured with the LLC.

### Cited Findings
- **von Oswald, Niklasson, Randazzo, Sacramento, Mordvintsev, Zhmoginov, Vladymyrov (2023), "Transformers Learn In-Context by Gradient Descent," ICML 2023, arXiv:2212.07677** [R] — [arXiv](https://arxiv.org/abs/2212.07677).
  - Construction: one LSA layer implements one GD step on in-context least squares.
  - Trained LSA weights empirically match this construction. Multi-layer models resemble iterated or curvature-corrected GD ("GD++").
  - Related [R]: von Oswald et al. 2023, "Uncovering mesa-optimization algorithms in Transformers," arXiv:2309.05858 — relevant to the *mesa-optimization* concern in alignment.
- **Ahn, Cheng, Daneshmand, Sra (2023), "Transformers learn to implement preconditioned gradient descent for in-context learning," NeurIPS 2023, arXiv:2306.00297** [R] — [arXiv](https://arxiv.org/abs/2306.00297).
  - The **global minimizer** of the one-layer LSA ICL loss with x ~ N(0, Σ) implements **one step of preconditioned GD**, with the preconditioner adapted to Σ and the prompt length.
  - For L layers, certain critical points implement L steps of preconditioned GD.
- **Zhang, Frei, Bartlett (2024), "Trained Transformers Learn Linear Models In-Context," JMLR 25, arXiv:2306.09927** [R] — [arXiv](https://arxiv.org/abs/2306.09927).
  - GF on one-layer LSA, from a specific initialization, on in-context linear regression with x ~ N(0, Λ) and N context examples, converges to the **global minimum**.
  - **[R, reconstructed]** The resulting predictor is ŷ_q = x_qᵀ Γ⁻¹ (1/N) Σ_i y_i x_i, with Γ = (1 + 1/N) Λ + (1/N) tr(Λ) I. This is one preconditioned GD step from zero and approaches OLS-like behaviour as N → ∞.
  - Robust to some task and query shifts, but **brittle to covariate-distribution shift** in the prompt.
  - **Assumptions:** linear attention, structured initialization (some blocks zero), Gaussian data.
- **Mahankali, Hashimoto, Ma (2023/2024), "One Step of Gradient Descent is Provably the Optimal In-Context Learner with One Layer of Linear Self-Attention," ICLR 2024, arXiv:2307.03576** [R] — [arXiv](https://arxiv.org/abs/2307.03576).
  - Isotropic Gaussian covariates: the global minimizer of the pretraining loss is one GD step with a near-optimal step size.
  - Non-isotropic covariates: preconditioned GD.
  - Nonlinear targets: still one GD step on the least-squares objective, i.e. a *linear* ICL bias.
- **Raventós, Paul, Chen, Ganguli (2023), "Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression," NeurIPS 2023, arXiv:2306.15063** [R] — [arXiv](https://arxiv.org/abs/2306.15063).
  - Below a **task-diversity threshold**, the transformer behaves like the Bayes estimator for the *finite pretraining task set* (dMMSE) and cannot solve new tasks.
  - Above the threshold, it behaves like **ridge regression**, the Bayes estimator for the Gaussian task prior, and so departs from the pretraining-distribution Bayes predictor while generalizing to unseen tasks.
- **Singh, Chan, Moskovitz, Grant, Saxe, Hill (2023), "The Transient Nature of Emergent In-Context Learning in Transformers," NeurIPS 2023, arXiv:2311.08360** [R] — [arXiv](https://arxiv.org/abs/2311.08360). Emergent ICL often **disappears with longer training**, replaced by in-weights learning; L2 regularization can make ICL more persistent.
- **Carroll, Hoogland, Farrugia-Roberts, Murfet (2025), "Dynamics of Transient Structure in In-Context Linear Regression Transformers," arXiv:2501.17745** (v2 Jan 2025; preprint under review) [V] — [arXiv](https://arxiv.org/abs/2501.17745v2).
  - **"Transient ridge":** with intermediate task diversity, transformers first behave like ridge regression and later specialize to the training tasks (dMMSE).
  - Explanation: **Bayesian internal model selection**, an evolving trade-off between loss and complexity, with complexity measured by the **local learning coefficient**.
- **Wurgaft, Lubana, Park, Tanaka, Reddy, Goodman (2025), "In-Context Learning Strategies Emerge Rationally," NeurIPS 2025, arXiv:2506.17859** [V] — [arXiv](https://arxiv.org/abs/2506.17859v1), [NeurIPS](https://neurips.cc/virtual/2025/poster/117195).
  - A hierarchical Bayesian, rational-analysis framework treats ICL strategies as Bayesian predictors and pretraining as posterior updating over strategies.
  - It "almost perfectly predicts Transformer next-token predictions throughout training without assuming access to its weights."
  - A model's preference for a strategy is governed by a **loss–complexity trade-off**.
  - It predicts a **superlinear** trend in the time to transition to memorization as task diversity increases.

### Inferences
- The ICL results are clean implicit-bias statements. Among the many parameter settings that could fit pretraining, GF on LSA selects the one implementing a *specific* learning algorithm, preconditioned one-step GD (ridge-like). Raventós/Carroll/Wurgaft show the selection is **dynamic**: a simpler, generalizing algorithm (ridge) is found first, and a more complex memorizing one (dMMSE) can win later. This parallels grokking (§7) with the roles reversed: here the general solution comes first.
- **Alignment relevance:** (a) "mesa-optimizer"-like internal algorithms arise from the implicit bias of standard training, not from any explicit objective. (b) The transience results warn that *capabilities can be lost* with continued training on narrow distributions. That matters for fine-tuning and continual training.
- The Zhang–Frei–Bartlett and Ahn et al. formulas agree on Γ, as I recall them [R]. Both give a closed form for "what the implicit bias selects".

### Gaps
- **Softmax** ICL theory is less complete. Unverified candidates:
  - Huang, Cheng, Liang, "In-Context Convergence of Transformers," ICML 2024, arXiv:2310.05249 [R].
  - Chen, Sheen, Wang, Yang, "Training Dynamics of Multi-Head Softmax Attention for In-Context Learning: Emergence, Convergence, and Optimality," arXiv:2402.19442 [R].
  - Zhang, Singh, Latham, Saxe, "Training Dynamics of In-Context Learning in Linear Attention," ICML 2025, arXiv:2501.16265 [R]: merged versus separate key–query parameterizations give abrupt versus saddle-to-saddle dynamics.
  - Park, Lubana, Pres, Tanaka, "Competition Dynamics Shape Algorithmic Phases of In-Context Learning," ICLR 2025, arXiv:2412.01003 [R].
- I could not re-verify the exact preconditioner formula of Zhang–Frei–Bartlett in this session.

---

## 6. Optimizer-dependent implicit bias in transformers: Adam/sign (ℓ∞), Muon/spectral, edge of stability, heavy-tailed class imbalance

### Takeaway
On separable multiclass linear problems, which include the last-layer and NTP abstractions of §2, the optimizer picks the margin geometry. GD finds the **ℓ2 (Frobenius)** max margin. **Adam and sign-like methods** find the **ℓ∞ (entrywise max-norm)** margin. AdamW solves an **ℓ∞-norm-constrained** problem with radius 1/λ. **Spectral descent and Muon** find the **spectral-norm** margin.

Since attention and NTP biases reduce to SVMs (§1–2), optimizer choice should change *which* token-selection and logit geometry is selected. This is direct only for linear models; it has not been proven for attention.

Adam's practical advantage on LMs is partly explained by **heavy-tailed class (token) imbalance**: GD under-trains rare tokens.

### Cited Findings
- **Zhang, Zou, Cao (2024), "The Implicit Bias of Adam on Separable Data," NeurIPS 2024, arXiv:2406.10650** [V] — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2ac79356a03fe5e9250e5e77ebc76e6e-Abstract.html), [arXiv](https://arxiv.org/abs/2406.10650).
  - For linear logistic regression on separable data, Adam's iterates converge to the **maximum ℓ∞-margin** classifier, argmax_{‖w‖_∞≤1} min_i y_i wᵀx_i. GD and SGD, with or without momentum, go to the max-ℓ2 margin instead.
  - Convergence takes polynomial time for a general class of diminishing learning rates.
  - **Assumptions [R]:** full-batch; the stability constant ε is negligible; diminishing step sizes.
- **Xie & Li (2024), "Implicit Bias of AdamW: ℓ∞-Norm Constrained Optimization," ICML 2024 (PMLR 235:54488–54510), arXiv:2404.04454** [V] — [PMLR](https://proceedings.mlr.press/v235/xie24e.html), [arXiv](https://arxiv.org/abs/2404.04454).
  - In the full-batch setting, AdamW with any non-increasing step-size schedule whose sum diverges converges to a **KKT point of min L(x) s.t. ‖x‖_∞ ≤ 1/λ** (λ = weight decay). For convex losses it reaches the constrained minimizer.
  - Proof route: Adam is viewed as smoothed SignGD, and normalized steepest descent with weight decay is related to Frank–Wolfe.
  - Requires **β1 ≤ β2**; there is a counterexample otherwise.
- **Fan, Schmidt, Thrampoulidis (2025), "Implicit Bias of Spectral Descent and Muon on Multiclass Separable Data," NeurIPS 2025, arXiv:2502.04664** [V] — [NeurIPS](https://neurips.cc/virtual/2025/poster/117324), [arXiv PDF](https://arxiv.org/pdf/2502.04664), [mlanthology](https://mlanthology.org/neurips/2025/fan2025neurips-implicit). v1 was titled "Implicit Bias of SignGD and Adam on Multiclass Separable Data".
  - Setting: multiclass linear classification with cross-entropy.
  - Normalized steepest descent, and its momentum variants, with respect to entrywise and Schatten p-norms converge to the **max-margin solution under that norm**: W^mm_{‖·‖} = argmax_{‖W‖≤1} min_{i, c≠y_i} (e_{y_i} − e_c)ᵀ W x_i.
  - **Spectral descent and Muon** converge to the **spectral-norm** max margin. **Adam** goes to the **max-norm** (entrywise ℓ∞) margin.
- **Follow-up, unverified content:** "From Spectral to Frobenius: When Muon Loses Its Spectral Implicit Bias," arXiv:2610.20112 (October 2026) [V-id; seen only as a search-result title and URL] — [arXiv PDF](https://arxiv.org/pdf/2610.20112). A search summary said the spectral-bias result does not carry over to certain settings. **Read before citing.**
- **Kunstner, Yadav, Milligan, Schmidt, Bietti (2024), "Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models," NeurIPS 2024 (spotlight), arXiv:2402.19449** [V] — [NeurIPS](https://neurips.cc/virtual/2024/poster/95059), [arXiv](https://arxiv.org/abs/2402.19449v1).
  - Under GD, rare tokens' losses decrease much more slowly than frequent ones'. Because most samples come from rare classes, the average loss falls slowly. Adam and sign-like methods do not suffer this.
  - The paper shows the effect on language transformers, vision CNNs and linear models. In a linear model, the imbalance causes ill-conditioning that Adam's normalization offsets.
  - The authors do **not** claim this is the only reason Adam outperforms GD.
- **Steepest-descent framing [R]:**
  - Bernstein & Newhouse (2024), "Old Optimizer, New Norm: An Anthology," arXiv:2409.20325 ([arXiv](https://arxiv.org/abs/2409.20325)). With EMA switched off, Adam/sign descent and Shampoo/Muon are steepest descent under the ℓ∞-type and spectral (operator) norms. This is exactly the norm that appears in the margin above.
  - Tsilivis, Vardi, Kempe, "Flavors of Margin: Implicit Bias of Steepest Descent in Homogeneous Neural Networks," ICLR 2025, arXiv:2410.22069 [R]: the extension to homogeneous nets.
- **Edge of stability and sharpness [R]:**
  - Cohen et al. (2022), "Adaptive Gradient Methods at the Edge of Stability," arXiv:2207.14484 ([arXiv](https://arxiv.org/abs/2207.14484)). Full-batch Adam on transformers drives the **preconditioned** sharpness to the "adaptive edge of stability" threshold, about 2(1+β1)/((1−β1)η), which is 38/η for β1 = 0.9.
  - Transformer-specific instabilities: attention-logit growth (Wortsman et al. 2023, arXiv:2309.14322) and attention-entropy collapse (Zhai et al., ICML 2023, arXiv:2303.06296) [R]. They link the growth of attention norms with sharpness — the same divergence of ‖W_K W_Qᵀ‖ that drives max-margin token selection.

### Inferences
- **Synthesis (inference, not a theorem):** if attention optimization reduces to Att-SVM (§1), then Adam should favour entrywise-ℓ∞ solutions, which are dense and spread across coordinates, and Muon should favour spectral-norm solutions, which use many directions with equal singular values. Plain GD with factorized K, Q favours nuclear-norm (low-rank) solutions. This predicts **optimizer-dependent attention-head rank and sparsity**. It is testable and, to my knowledge, unverified for attention.
- The rare-token imbalance and the NTP finite-plus-margin decomposition interact. GD's slow progress on rare tokens means the rare-token finite component (log-odds) is reached late, while Adam equalizes per-coordinate progress. The geometry learned for rare tokens is therefore optimizer-dependent.
- The same norm growth produces both max-margin token selection (useful sparsity) and attention-entropy collapse and logit-growth instabilities (harmful). QK-norm and similar interventions directly cap the implicit-bias mechanism of §1.

### Gaps
- No verified result covers Adam, sign or Muon implicit bias for **softmax attention** (as opposed to linear classifiers).
- Unverified candidates:
  - Vasudeva, Lee, Sharan, Soltanolkotabi 2025, "The Rich and the Simple: On the Implicit Bias of Adam and SGD" [R, ID uncertain].
  - A 2025 paper reporting that Muon beats Adam on tail-end associative-memory learning [R, authors and ID uncertain].
  - Chen, Li, Liu 2025, "Muon Optimizes Under Spectral Norm Constraints" [R, ID uncertain].
  - Ahn et al., "Linear attention is (maybe) all you need," ICLR 2024, arXiv:2310.01082 [R].
  - Zhang et al., "Why Transformers Need Adam: A Hessian Perspective," NeurIPS 2024, arXiv:2402.16788 [R].
- Edge-of-stability statements above are [R].

---

## 7. Grokking and algorithmic tasks: implicit-bias explanations

### Takeaway
Grokking — delayed generalization long after training accuracy saturates — is well explained by **competition between two implicit biases or solution types**. Early in training, a lazy, kernel-like, memorizing solution forms. Later, weight decay or margin maximization favours a lower-norm, **more efficient** generalizing circuit, such as the Fourier/trigonometric algorithm for modular addition. The transition timing depends on initialization scale, weight decay and dataset size.

### Cited Findings
- **Power, Burda, Edwards, Babuschkin, Misra (2022), "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets," arXiv:2201.02177** (ICLR 2022 MATH-AI workshop) [R] — [arXiv](https://arxiv.org/abs/2201.02177). Small transformers on binary-operation tables generalize long after memorizing. The delay shrinks with more data, and weight decay is the most effective intervention.
- **Nanda, Chan, Lieberum, Smith, Steinhardt (2023), "Progress measures for grokking via mechanistic interpretability," ICLR 2023, arXiv:2301.05217** [R] — [arXiv](https://arxiv.org/abs/2301.05217).
  - Model: one-layer transformer on (a + b) mod 113.
  - Inputs are embedded as (cos ω_k a, sin ω_k a) for a few key frequencies ω_k = 2πk/p. Trig identities produce cos ω_k(a+b) and sin ω_k(a+b). Logits for c are ∝ Σ_k cos ω_k(a + b − c).
  - Progress measures (restricted and excluded loss) reveal three phases: **memorization → circuit formation → cleanup**. The cleanup phase is driven by weight decay.
- **Liu, Michaud, Tegmark (2022/2023), "Omnigrok: Grokking Beyond Algorithmic Data," ICLR 2023, arXiv:2210.01117** [R] — [arXiv](https://arxiv.org/abs/2210.01117). Proposes an "LU mechanism": training loss is L-shaped and test loss U-shaped in weight norm. Grokking follows from large initialization norm plus weight decay drifting toward a "Goldilocks" norm.
- **Varma, Shah, Kenton, Kramár, Kumar (2023), "Explaining grokking through circuit efficiency," arXiv:2309.02390** (Google DeepMind) [V] — [arXiv](https://arxiv.org/abs/2309.02390v1).
  - Grokking occurs when a task has a memorizing solution and a generalizing solution. The generalizing one is **slower to learn but more "efficient"**: it produces larger logits for the same parameter norm. **Weight decay** therefore favours it over time.
  - Memorizing circuits become less efficient as the dataset grows, which implies a **critical dataset size**.
  - The paper predicts and confirms **"ungrokking"** (test accuracy falling back from perfect) and **"semi-grokking"** (partial delayed generalization).
  - Venue beyond arXiv not verified.
- **Margin/kernel accounts [R]:**
  - Lyu, Jin, Li, Du, Lee, Hu, "Dichotomy of Early and Late Phase Implicit Biases Can Provably Induce Grokking," ICLR 2024, arXiv:2311.18817 ([arXiv](https://arxiv.org/abs/2311.18817)). With large initialization and small weight decay, homogeneous nets first fit with the kernel predictor and then transition sharply to a min-norm/max-margin predictor. They also show "misgrokking".
  - Kumar, Bordelon, Gershman, Pehlevan, "Grokking as the Transition from Lazy to Rich Training Dynamics," ICLR 2024, arXiv:2310.06110.
  - Morwani, Edelman, Oncescu, Zhao, Kakade, "Feature Emergence via Margin Maximization: Case Studies in Algebraic Tasks," ICLR 2024, arXiv:2311.07568. **Max-margin** one-hidden-layer solutions for modular addition (and other group tasks) use Fourier features or irreducible representations. This links the Nanda et al. circuit directly to implicit max-margin bias.
- **Numerical-stability account [R]:** Prieto, Barsbey, Mediano, Birdal, "Grokking at the Edge of Numerical Stability," ICLR 2025, arXiv:2501.04697.
  - After memorization, cross-entropy pushes along a "naïve loss minimization" direction, scaling up the logits (the same norm divergence as in §1–2).
  - This leads to **Softmax Collapse** from floating-point errors and stalls generalization.
  - Proposed fixes: StableMax and ⊥Grad.
- **Implicit reasoning [V-id only]:** "Grokked Transformers are Implicit Reasoners: A Mechanistic Journey to the Edge of Generalization," arXiv:2405.15071 ([arXiv PDF](https://arxiv.org/pdf/2405.15071)). Authors and venue (Wang, Yue, Su, Sun; NeurIPS 2024) are [R]. Grokking enables in-distribution composition and comparison of facts, but composition generalizes poorly out of distribution.

### Inferences
- Grokking is the clearest controlled case where **two implicit biases act on different time-scales**: early kernel/lazy or memorization, late margin or norm-efficiency. Weight decay makes the late bias explicit. Prieto et al. show that the cross-entropy "margin drive" (norm growth) can itself *block* the transition through numerical saturation.
- The Fourier circuit is predicted by max-margin theory (Morwani et al.), which links mechanistic interpretability findings to implicit-bias theory. For alignment, this is a template for predicting *which* circuit a model will eventually adopt: the norm-efficient one under the optimizer's geometry.

### Gaps
- All items in this section except Varma et al. are [R] and were not re-verified this session.
- No verified result proves grokking dynamics for a full softmax transformer. The theory covers homogeneous or one-hidden-layer models; the transformer evidence is empirical or mechanistic.

---

## 8. Length and compositional generalization failures through implicit bias (reversal curse, out-of-context reasoning)

### Takeaway
Some generalization failures that expressivity cannot explain do follow from **gradient dynamics and implicit bias**:
- **Reversal curse.** Training on "A → B" strengthens A→B weights but leaves B→A weights unchanged, because the effective weights are asymmetric.
- **Out-of-context reasoning.** Factorized output–value matrices create a **nuclear-norm** bias that links co-occurring facts. The same mechanism yields both correct generalization and *hallucination*, depending on whether the linked concepts are causally related.
- **Length generalization.** Programs with short RASP-L descriptions generalize (§3).

### Cited Findings
- **Berglund, Tong, Kaufmann, Balesni, Stickland, Korbak, Evans (2023/2024), "The Reversal Curse: LLMs trained on 'A is B' fail to learn 'B is A'," ICLR 2024, arXiv:2309.12288** [R] — [arXiv](https://arxiv.org/abs/2309.12288).
  - Fine-tuning on "A is B" (e.g. fictitious celebrities) gives near-chance likelihood for "B is A".
  - Real-world reversals also fail (e.g. GPT-4 parent–child facts).
- **Zhu, Huang, Zhang, Jordan, Jiao, Tian, Russell (2024), "Towards a Theoretical Understanding of the 'Reversal Curse' via Training Dynamics," NeurIPS 2024, arXiv:2405.04669** [V] — [arXiv](https://arxiv.org/abs/2405.04669), [NeurIPS](https://neurips.cc/virtual/2024/poster/95214).
  - The reversal curse "cannot be explained by expressivity", since a model that can express A→B can express B→A.
  - Training-dynamics analysis covers a bilinear model and a one-layer transformer. "The increase of weights from a token A to token B during training does not necessarily cause the increase of the weights from B to A" — the effective weights are asymmetric.
  - A one-layer transformer trained on "A → B" and "B → C" **fails to conclude "A → C" without chain-of-thought**.
  - Multi-layer experiments support the theory.
  - **Assumptions [R]:** one-layer, simplified or reparameterized models; analysis of the first-order gradient effect.
- **Huang, Zhu, Guo, Jiao, Sojoudi, Jordan, Russell, Mei (2025), "Generalization or Hallucination? Understanding Out-of-Context Reasoning in Transformers," NeurIPS 2025, arXiv:2506.10887** (v4 Feb 2026) [V] — [arXiv](https://arxiv.org/abs/2506.10887), [NeurIPS proceedings](https://papers.neurips.cc/paper_files/paper/2025/hash/cc7c9c8e4a84b0ca00d874e1a8938644-Abstract-Conference.html).
  - Generalization and hallucination after fine-tuning on new facts share one mechanism: **out-of-context reasoning (OCR)**, deducing implications by associating concepts that need not be causally linked.
  - Across five LLMs, causally related concept pairs (e.g. "lives in" → "speaks") generalize correctly, while unrelated ones (e.g. "lives in" → "codes in") hallucinate.
  - **Theory:** a one-layer, single-head, attention-only transformer with **factorized output and value matrices** learns a synthetic OCR task; a model with **combined** weights cannot.
  - OCR is attributed to GD's implicit bias toward **minimizing the nuclear norm of the combined output–value matrix**.
- **Length generalization:** see Zhou et al. (RASP-L, [R]) and the formal framework of Huang et al. (ICLR 2025, [R]) in §3.

### Inferences
- Reversal-curse and OCR theory are two sides of one parameterization effect:
  - **Asymmetric, non-factorized** effective weights do not propagate the gradient for A→B into B→A (reversal fails).
  - **Factorized** weights with a nuclear-norm bias *share* structure across facts, which drives transfer even when the transfer is unwarranted (hallucination).

  This is the same Frobenius-versus-nuclear dichotomy as in §1 (Tarzanagh et al., Sheen et al.), applied to the value–output circuit.
- **Alignment relevance:** "out-of-context reasoning" from fine-tuning data is a recognized safety concern (models inferring facts or policies never stated together). Huang et al. 2025 give a mechanistic, implicit-bias account of when such inferences are made, and show that the same bias causes both generalization and hallucination.

### Gaps
- Unverified related work:
  - Kitouni et al. 2024, "The Factorization Curse: Which Tokens You Predict Underlie the Reversal Curse and More," NeurIPS 2024, arXiv:2406.05183 [R].
  - Abbe et al. 2024, "How Far Can Transformers Reason? The Globality Barrier and Inductive Scratchpad," NeurIPS 2024, arXiv:2406.06467 [R].
  - Kazemnejad et al. 2023 on positional encodings and length generalization, NeurIPS 2023, arXiv:2305.19466 [R].
- No verified theory addresses the reversal curse in multi-layer transformers or at LLM scale.

---

## Key insights for the main body
1. **Softmax and cross-entropy turn the "max-margin" bias into a token-selection bias.** With one-layer attention, GD drives ‖W‖ → ∞ along the direction of an attention SVM that separates selected from non-selected tokens, so attention becomes sparse (hard retrieval). This is the transformer analogue of Soudry et al. (2018) (Tarzanagh et al. 2023 ×2; Vasudeva et al. TMLR 2025; Julistiono et al. JMLR 2026).
2. **Parameterization and optimizer pick the norm.** A combined W_KQ gives Frobenius. Factorized W_K W_Qᵀ (Sheen et al. 2024; Tarzanagh et al. 2023) or W_O W_V (Huang et al. NeurIPS 2025) gives nuclear norm, i.e. low rank. ℓ_p mirror descent gives ℓ_p. Adam gives ℓ∞ and Muon/spectral descent gives the spectral norm (Zhang–Zou–Cao 2024; Xie–Li 2024; Fan–Schmidt–Thrampoulidis 2025). The attention-specific Adam/Muon versions are open.
3. **NTP has a "finite + margin" decomposition.** Logits converge to log-odds matching within each context's support (finite) plus a diverging max-margin component that depends only on the support pattern (Thrampoulidis 2024; Zhao et al. COLM 2024). This explains subspace collapse of contexts with identical next-token sets and gives a route to linear, near-orthogonal concept representations (Jiang et al. ICML 2024; Wu & Papyan NeurIPS 2024).
4. **Mixing versus selecting.** Within an SCC or support, the model *mixes* (finite component); across them, it *selects* (margin). The same pattern appears in attention (Li et al. AISTATS 2024: hard retrieval plus soft composition) and in NTP logits.
5. **Transformers carry a robust simplicity bias** toward low sensitivity, low Fourier degree and low-order statistics:
   - at initialization and after training (Bhattamishra et al. ACL 2023; Vasudeva et al. ICLR 2025);
   - in OOD extrapolation, the min-degree interpolator (Abbe et al. ICML 2023 Outstanding / JMLR 2024);
   - in learning order (Rende et al. NeurIPS 2024; Belrose et al. ICML 2024).

   Hahn & Rofin (ACL 2024 Best Paper) give a landscape reason: sensitive functions live at sharp, isolated minima.
6. **Dynamics are stage-wise and low-rank-first.** Weight updates grow in rank gradually (Boix-Adserà et al. NeurIPS 2023). Induction heads emerge abruptly from interacting subcircuits with data-dependent timing (Singh et al. ICML 2024). Pure attention has an architectural rank-collapse bias that residuals counteract (Dong et al. 2021 [R]).
7. **ICL algorithms are implicit-bias selections.** LSA trained by GF converges to one-step preconditioned GD (ridge-like) [R: von Oswald; Ahn; Zhang–Frei–Bartlett; Mahankali]. Which algorithm emerges, and whether it persists, depends on task diversity and training time. A loss–complexity trade-off (Bayesian model selection with a simplicity prior) explains transient ridge and the move to memorization (Carroll et al. 2025; Wurgaft et al. NeurIPS 2025).
8. **Grokking is a time-scale separation between two implicit biases.** Early memorization or kernel behaviour gives way to a late, norm-efficient generalizing circuit under weight decay or margin (Varma et al. 2023; [R] Lyu et al., Morwani et al., Nanda et al.).
9. **Some "reasoning failures" are implicit-bias artifacts, not expressivity limits.** The reversal curse comes from asymmetric gradient updates (Zhu et al. NeurIPS 2024). OCR generalization and hallucination come from the nuclear-norm bias of factorized value–output weights (Huang et al. NeurIPS 2025). Both bear directly on alignment-relevant behaviour after fine-tuning.

## Open problems
1. **Multi-layer and residual attention SVMs.** Characterize the implicit bias of GD on depth-L transformers with residual streams, MLPs and LayerNorm, which are non-homogeneous. Is there a layer-wise or compositional SVM, and how do heads split margin constraints? Julistiono et al. (JMLR 2026) state this is open. The non-homogeneous KKT result (arXiv:2502.16075) is a possible tool.
2. **Global convergence and rates without near-orthogonality.** Current global or polynomial-rate results need strong token geometry or overparameterization that makes the SVM feasible. Characterize basins and locally optimal token selections for realistic embeddings.
3. **Optimizer-specific attention geometry.** Prove or refute that Adam/sign and Muon on attention converge to ℓ∞ and spectral-norm Att-SVMs, and measure the resulting attention-head rank and sparsity in real models. A Muon follow-up from October 2026 (arXiv:2610.20112) suggests the spectral bias can be lost in some settings; unverified.
4. **NTP implicit bias at LLM scale.** Extend the finite-plus-margin and sparse-plus-low-rank theory to (a) one-epoch or online training over vast numbers of distinct contexts, where separability is far from reached, (b) tied embeddings, and (c) jointly trained attention and embeddings. Connect it quantitatively to the softmax bottleneck and to observed linear representations.
5. **From simplicity bias to dynamics proofs.** Prove that GD on softmax transformers converges to min-degree or min-sensitivity interpolators (Abbe et al. evidence for transformers is empirical; Hahn–Rofin is a landscape argument), and characterize when chain-of-thought or scratchpads escape the bias.
6. **Predicting transitions.** Give theory that predicts *when* abrupt transitions happen (induction heads, grokking, ICL → in-weights learning) from data statistics and optimizer hyperparameters. The LLC/SLT and rational-analysis frameworks are descriptive and predictive, but not yet derived from GD dynamics on transformers.
7. **Implicit-bias-aware alignment.** Use the parameterization dependence (factorized → nuclear-norm transfer; Huang et al. 2025) to design fine-tuning that controls out-of-context generalization versus hallucination, and use the asymmetry results (Zhu et al. 2024) to anticipate knowledge-asymmetry failures.
8. **Bibliographic follow-ups for the writer.** Before final citation, verify all [R] items, especially ICL theory (von Oswald, Ahn, Zhang–Frei–Bartlett, Mahankali, Raventós, Singh 2023), training dynamics (Tian ×2, Bietti, Olsson, Reddy, Dong) and grokking (Power, Nanda, Liu, Lyu, Morwani, Prieto). Also check whether 2025–2026 papers on multi-layer attention implicit bias exist; my search on this was cut off by the search budget.
