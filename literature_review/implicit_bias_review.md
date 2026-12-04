# Implicit Biases in Deep Networks: From Linear Models to Frontier Models, with Implications for Alignment

*Literature review for the `implicit_bias` project. December 2026.*

This file is generated from `implicit_bias_review.tex` and `references.bib` in this directory by `make md` (`tools/tex2md.py`); the PDF is `implicit_bias_review.pdf`. Sections 1 to 6 are the main body; the appendix after the references has the formal statements, per-architecture details, tables and an annotated reading list. Rigor labels: [P] proven in a stated model, [C] conjecture, [E] controlled experiment, [O] observational, [A] conceptual argument, [prelim.] 2025 to 2026 preprint not yet peer reviewed.

## Abstract

Over-parameterized networks fit their training data in many ways; which fit they reach is decided by the training procedure itself (optimizer geometry, parameterization, initialization scale and shape, step size, noise, and loss). This review surveys what is known about that implicit selection. In linear and multilinear models the theory is mature: gradient methods select minimum-norm or maximum-margin solutions whose norm is set by the optimizer, and factorized models (diagonal and deep linear networks, matrix and tensor factorizations, polynomial networks) acquire low-rank, sparse or small-subnetwork biases through incremental, saddle-to-saddle dynamics that are often *not* captured by any norm. For ReLU networks and transformers there are sharp results in stylized regimes (KKT points of margin problems, attention as max-margin token selection, next-token-prediction geometry) and robust empirical simplicity biases. For reinforcement learning the theory is thin: there is no exact analysis of temporal-difference learning or policy gradient in deep linear networks, while for RL fine-tuning of language models a consistent but mostly empirical picture has emerged (KL-minimal, sparse, low-rank, support-preserving updates; entropy collapse; likelihood displacement). At frontier scale, the most alignment-relevant evidence comes from how narrow fine-tuning generalizes (emergent misalignment, persona directions, subliminal learning). We label every claim by rigor, collect formal statements and per-architecture detail in an appendix, and pose fourteen open questions on implicit bias for alignment.

# 1 What is implicit bias? Definition and taxonomy

**Definition.** Let $L_S(\theta)$ be the training loss of $f_\theta$ on data $S$, with many (near-)global minimizers. A training procedure $\mathcal{A}$ (optimizer, parameterization, initialization, step-size schedule, noise, loss, stopping time) selects one of them. Its *implicit bias* is this selection rule $S\mapsto\mathcal{A}(S)$ in the absence of an explicit regularizer (Neyshabur, Tomioka, and Srebro 2015; Chiyuan Zhang et al. 2017; Vardi 2023). When a variational form exists it reads $\mathcal{A}(S)=\mathop{\mathrm{arg\,min}}\lbrace R(f):f\text{ fits }S\rbrace $, or “the $\|\cdot\|$-max-margin direction” for exponentially tailed classification losses.

**Taxonomy.** *Sources:* optimizer geometry (Gunasekar et al. 2018a); parameterization, since GD on $w=G(\theta)$ is often mirror descent on $w$ (Woodworth et al. 2020; Z. Li et al. 2022); initialization scale and shape (Chizat, Oyallon, and Bach 2019; Azulay et al. 2021; Kunin et al. 2024); step size and noise (Barrett and Dherin 2021; Z. Li, Wang, and Arora 2022; Damian, Nichani, and Lee 2023). *Characterizations:* *variational* (argmin of a complexity measure, or KKT point of a margin problem); *trajectory* (the output is described by the path, e.g. greedy rank-by-rank learning), which is unavoidable when no norm works (Razin and Cohen 2020; Z. Li, Luo, and Lyu 2021); and *stability* (only minima with $\lambda_{\max}(\nabla^2L)\le2/\eta$ are linearly stable) (Mulayoff, Michaeli, and Soudry 2021). *Space:* a parameter-space bias $\min\|\theta\|_2^2$ induces the function-space *representation cost* $R(f)=\min\lbrace \|\theta\|_2^2:f_\theta=f\rbrace $, e.g. $\ell_{2/L}$ for depth-$L$ diagonal networks, Schatten-$2/L$ for deep matrix factorization, $\int|f''|$ for univariate two-layer ReLU networks (Gunasekar et al. 2018b; Savarese et al. 2019). *Regime:* large initialization gives *lazy* (NTK) training, biased toward the minimum RKHS norm relative to initialization (Jacot, Gabriel, and Hongler 2018; Chizat, Oyallon, and Bach 2019); small initialization gives the *rich* regime with sparsity and rank biases (Woodworth et al. 2020).

**Rigor labels.** [P] theorem in a stated (usually stylized) model; [C] conjecture; [E] controlled experiment; [O] observational; [A] conceptual argument; [prelim.] 2025–2026 preprint, not yet peer reviewed. Formal statements are in the appendix.

# 2 Implicit bias across architectures

**Linear models and optimizer geometry (App. B).** GD on underdetermined least squares reaches $\mathop{\mathrm{arg\,min}}\lbrace \|w-w_0\|_2:Xw=y\rbrace $, and mirror descent reaches the minimum-Bregman interpolant (Gunasekar et al. 2018a; Azizan and Hassibi 2019) [P]. On separable data with logistic loss, $w_t/\|w_t\|$ converges to the $\ell_2$-SVM direction with $\|w_t\|\sim\log t$ and error $O(1/\log t)$ (Soudry et al. 2018; Ji and Telgarsky 2019b) [P]. Steepest descent in a norm $\|\cdot\|$ selects the $\|\cdot\|$-max-margin direction. Hence sign-GD/Adam ($\epsilon\to0$) select the $\ell_\infty$ margin (Chenyang Zhang, Zou, and Cao 2024), AdamW reaches a KKT point of $\min L$ s.t. $\|w\|_\infty\le1/\lambda$ (Xie and Li 2024), Muon/spectral descent select the spectral-norm margin (Fan, Schmidt, and Thrampoulidis 2025), and homogeneous networks reach KKT points of the corresponding margin problems (Tsilivis et al. 2025) [P]. These biases are fragile: per-sample Adam (Baek, Song, and Yun 2026), learning-rate schedules and finite Newton–Schulz iterations (Gronich and Vardi 2026b; Y. Wu, Mansouri, and Zhu 2026) [prelim.] change them.

**Diagonal networks, matrix factorization, DLNs (App. C).** For $\beta=u\odot u-v\odot v$ at initialization scale $\alpha$, the gradient-flow interpolant minimizes $Q_\alpha(\beta)=\alpha^2\sum_iq(\beta_i/\alpha^2)$ with $q(z)=2-\sqrt{4+z^2}+z\,\mathrm{arcsinh}(z/2)$, interpolating between $\ell_1$ ($\alpha\to0$) and $\ell_2$ ($\alpha\to\infty$) (Woodworth et al. 2020) [P]. SGD noise and large steps act through a smaller *effective* initialization (Pesme, Pillaud-Vivien, and Flammarion 2021; Even et al. 2023), and $\alpha\to0$ gives saddle-to-saddle dynamics (Pesme and Flammarion 2023) [P]. In matrix sensing, the minimum-nuclear-norm conjecture (Gunasekar et al. 2017) holds for commuting measurements at any depth (Arora, Cohen, Hu, et al. 2019), yet GD can drive *all* norms to infinity while lowering rank (Razin and Cohen 2020); infinitesimal initialization yields greedy low-rank learning (Z. Li, Luo, and Lyu 2021), and small random initialization acts as a spectral method (Stöger and Soltanolkotabi 2021) [P]. For DLNs $W_e=W_N\cdots W_1$, gradient flow conserves $W_{j+1}^\top W_{j+1}-W_jW_j^\top$ (Arora, Cohen, and Hazan 2018; Marcotte, Gribonval, and Peyré 2023); under balanced initialization $\dot W_e=-\sum_{j}(W_eW_e^\top)^{\frac{j-1}{N}}\nabla L(W_e)(W_e^\top W_e)^{\frac{N-j}{N}}$, which is not a gradient flow, and singular values obey $\dot\sigma_r=-N\sigma_r^{2-2/N}\langle\nabla L,u_rv_r^\top\rangle$, so modes are learned one at a time (Saxe, McClelland, and Ganguli 2014; Arora, Cohen, Hu, et al. 2019) [P]. With logistic loss the layers align toward the $\ell_2$-margin predictor, while linear convolutional networks get an $\ell_{2/L}$ penalty on Fourier coefficients (Ji and Telgarsky 2019a; Gunasekar et al. 2018b; Yun, Krishnan, and Mobahi 2021) [P]. Saddle-to-saddle rank growth from small generic initialization is conjectured (Jacot et al. 2021) [C]. Step size and noise add flatness biases: GD $\approx$ flow on $L+\tfrac{\eta}{4}\|\nabla L\|^2$, and label-noise SGD descends $\operatorname{tr}\nabla^2L$ on the zero-loss manifold (Barrett and Dherin 2021; Z. Li, Wang, and Arora 2022).

**Deep polynomial networks (App. D).** With activation $t^r$ the function space is a semialgebraic set (its closure is the *neurovariety*) (Kileel, Trager, and Bruna 2019; Marchetti et al. 2025), and the network is homogeneous of degree $(r^L-1)/(r-1)$ in its parameters, so margin theory applies. Quadratic networks are PSD factorizations: weight decay gives the nuclear norm and small initialization gives low rank (Du and Lee 2018; Yuanzhi Li, Ma, and Zhang 2018) [P]. Subnetworks give singularities of the neuromanifold that, in MLPs but not CNNs, are often critical points of the squared loss, which is argued to make them attract training (Shahverdi, Marchetti, and Kohn 2026); for large degree the critical points of the parameterization are exactly subnetworks (Kohn et al. 2026) ([P] geometry, [prelim.]). $\Pi$-nets are understood only in the lazy regime (Choraria et al. 2022).

**Tensor networks (App. E).** “TTN” has two readings and we cover both: *tree tensor networks* (hierarchical Tucker, with Tucker as the star tree and tensor-train/MPS as the caterpillar tree) and *tensor-train networks*; CP and Tucker are context. Small-initialization GD lowers a *rank of the format*, not a norm. For CP, component norms grow like $\|W_r\|^{2-2/N}$, giving greedy low-rank learning ([P] rank one; [E] beyond) (Razin, Maman, and Cohen 2021), amplified polynomially by factor depth (Hariz et al. 2022). Deep Tucker lowers multilinear rank via structured core sparsity (Hariz et al. 2024) [P]. Tree tensor networks lower hierarchical rank along the dimension tree, which for convolutional arithmetic circuits is a *locality* bias; countering it improves CNNs on non-local tasks (Razin, Maman, and Cohen 2022) ([P], [E]), and locally connected networks can accurately predict data if and only if the data have low entanglement across canonical partitions (Alexander et al. 2023). For TT/MPS the evidence is empirical only (Milanesi et al. 2021).

**ReLU networks (App. F).** For homogeneous networks with exponentially tailed loss, gradient flow converges in direction to a KKT point of $\min\|\theta\|^2$ s.t. $y_if(\theta;x_i)\ge1$ (Lyu and Li 2020; Ji and Telgarsky 2020) [P], which need not be even a local max-margin solution (Vardi, Shamir, and Srebro 2022). At infinite width this becomes max-margin in the variation norm $\mathcal F_1$ (Chizat and Bach 2020) [P]. For square loss no explicit regularizer $R(\theta)$ captures gradient flow (Vardi and Shamir 2021) [P]. Positive results are regime-specific [P]: function-space norms and convex duals (Savarese et al. 2019; Ongie et al. 2020; Pilanci and Ergen 2020); small-initialization early alignment, giving sparse solutions but sometimes spurious stationary points (Boursier and Flammarion 2025a); and minima stability, which bounds a weighted $\int|f''|$ (Mulayoff, Michaeli, and Soudry 2021) but suffers a curse of dimensionality (Liang et al. 2025). Depth plus $\ell_2$ regularization favors low bottleneck rank ([P] for minimizers, [C] for GD) (Jacot 2023b; Galanti et al. 2024), strongly enough that deep neural collapse is not optimal beyond two layers or classes (Súkeník, Mondelli, and Lampert 2024). Empirical spectral and simplicity biases underlie shortcut learning (Rahaman et al. 2019; H. Shah et al. 2020) [E].

**Transformers (App. G).** In one softmax-attention layer, GD drives $\|W\|\to\infty$ toward an *attention SVM* separating each sequence’s selected token from the rest, so attention becomes hard selection. The norm depends on the parameterization and optimizer: Frobenius for a combined $W$, nuclear for $W_KW_Q^\top$, $\ell_p$ for mirror descent (Ataee Tarzanagh, Li, Thrampoulidis, et al. 2023; Sheen et al. 2024; Julistiono, Ataee Tarzanagh, and Azizan 2026) ([P], mostly local). In next-token prediction, logits split into a finite part matching log-odds on each context’s support and a diverging max-margin part fixed by the support pattern (Thrampoulidis 2024; Zhao et al. 2024) [P], a route to collapse and linear concept representations (Jiang et al. 2024). Transformers favor low-sensitivity, low-degree functions (Bhattamishra et al. 2023; Abbe et al. 2023) [E], and transformers computing sensitive functions occupy isolated points in parameter space (Hahn and Rofin 2024) [P]. Linear attention trained on regression learns one step of preconditioned GD (Ahn et al. 2023; R. Zhang, Frei, and Bartlett 2024) [P]; which in-context algorithm wins, and for how long, follows a loss–complexity trade-off (Carroll et al. 2025) ([E], [prelim.]). Training dynamics explain the reversal curse (Hanlin Zhu et al. 2024), and a nuclear-norm bias of factorized attention weights explains out-of-context reasoning, the source of both generalization and hallucination (Y. Huang et al. 2025) ([P], stylized).

| Architecture       | Setting                | What is implicitly minimized / selected                                                                   | Rigor       | Key refs                                                                                                      |
|:-------------------|:-----------------------|:----------------------------------------------------------------------------------------------------------|:------------|:--------------------------------------------------------------------------------------------------------------|
| Linear models      | GD, MD, steepest desc. | min-$\ell_2$/Bregman interpolant; $\Vert \cdot\Vert $-max-margin (GD $\ell_2$, Adam $\ell_\infty$, Muon spectral) | P (fragile) | Soudry et al. (2018); Xie and Li (2024); Fan, Schmidt, and Thrampoulidis (2025)                               |
| Diagonal net       | GF, init $\alpha$      | $Q_\alpha$: $\ell_1$ ($\alpha\to0$) to $\ell_2$; noise shrinks effective $\alpha$                         | P           | Woodworth et al. (2020); Pesme, Pillaud-Vivien, and Flammarion (2021)                                         |
| Matrix fact./DLN   | GF, small init         | greedy low rank (not a norm); nuclear norm if commuting; $\ell_2$ margin, $\ell_{2/L}$ (conv)             | P / C       | Arora, Cohen, Hu, et al. (2019); Razin and Cohen (2020); Z. Li, Luo, and Lyu (2021); Ji and Telgarsky (2019a) |
| Polynomial net     | GF                     | low rank (quadratic); subnetworks = singular strata                                                       | P / prelim. | Yuanzhi Li, Ma, and Zhang (2018); Shahverdi, Marchetti, and Kohn (2026); Kohn et al. (2026)                   |
| CP / Tucker        | GF, small init         | CP rank (greedy); multilinear rank (core sparsity)                                                        | P (partly)  | Razin, Maman, and Cohen (2021); Hariz et al. (2024)                                                           |
| Tree TN / TT       | GF, small init         | hierarchical rank $\Rightarrow$ locality; TT ranks                                                        | P / E (TT)  | Razin, Maman, and Cohen (2022); Milanesi et al. (2021)                                                        |
| ReLU               | GF, exp. tail / square | KKT of $\ell_2$ margin; $\mathcal F_1$ margin; no $R(\theta)$ for square loss                             | P           | Lyu and Li (2020); Chizat and Bach (2020); Vardi and Shamir (2021)                                            |
| Transformer        | GD, 1 layer / NTP      | Att-SVM (Frob./nuclear/$\ell_p$); finite + margin logits; low sensitivity                                 | P / E       | Ataee Tarzanagh, Li, Thrampoulidis, et al. (2023); Thrampoulidis (2024); Hahn and Rofin (2024)                |
| Linear/DLN in RL   | TD, PG                 | TD: other min-norm fixed point, rank collapse; PG: high-entropy optimum                                   | P (linear)  | C. Xiao et al. (2022); A. Kumar et al. (2021); Hu, Ji, and Telgarsky (2022)                                   |
| LLM RL fine-tuning | PPO, GRPO, DPO         | KL-minimal, sparse, low-rank updates; entropy collapse; displacement                                      | E / prelim. | Shenfeld, Pari, and Agrawal (2026); Mukherjee et al. (2025); Razin, Malladi, et al. (2025)                    |

*Table 1.* Implicit biases by architecture. P = proven (stylized model), C = conjectured, E = controlled experiments.

# 3 Implicit bias under reinforcement learning

**DLNs and linear models under TD and policy gradient (App. H).** This literature is thin: we found no exact (Saxe/Arora-style) analysis of online semi-gradient TD, Q-learning or policy gradient (PG) in a deep linear network with general inputs. The nearest results: (a) Expected linear TD, $\dot\theta=b-A\theta$ with $A=\Phi^\top D(I-\gamma P)\Phi$, is not a gradient flow, and eigencomponent $i$ of $P$ is learned at rate $1-\gamma\lambda_i$: non-smooth components come first (Lyle et al. 2022). (b) Over-parameterized linear TD converges to a minimum-norm Bellman solution different from residual minimization’s (C. Xiao et al. 2022) [P]. (c) Fitted Q-iteration with a DLN compounds per-iteration low-rank bias into effective-rank collapse (A. Kumar et al. 2021) [P]; TD’s SGD-noise regularizer rewards feature co-adaptation (A. Kumar et al. 2022). (d) Two-layer linear TD with one-hot inputs learns the top invariant subspace of $P^\pi$ or collapses under sparse reward (Le Lan et al. 2023; Lyle, Rowland, and Dabney 2022), and deep linear self-distillation suppresses noisy features more with depth (Littwin et al. 2024) [P]. (e) PG on linear LQR controllers is not Euclidean min-norm; extrapolation depends on exploration (Razin, Alexander, et al. 2024) [P]; linear-softmax actor-critic prefers high-entropy optimal policies (Hu, Ji, and Telgarsky 2022) [P]; softmax PG approaches determinism at rate $\Theta(1/t)$ (J. Mei et al. 2020). An elementary observation of ours (not a published result, App. H.4): any update $\dot W_j=-(\prod_{i\gt j}W_i)^\top G(\prod_{i\lt j}W_i)^\top$ with a common $G$ conserves balancedness even if $G$ is not a gradient. Semi-gradient TD and PG have this form, so the depth-$N$ dynamics hold with a bootstrapped $G$ (cf. Q1–Q2).

**RL fine-tuning of LLMs (App. H.5).** The picture is consistent but empirical [E]. On-policy RL is biased toward the KL-closest solution to the base model and forgets less than SFT (Shenfeld, Pari, and Agrawal 2026), plausibly because of on-policy data (H. Chen et al. 2026). Its updates are sparse (Mukherjee et al. 2025), rank-1-sufficient ((Schulman and Thinking Machines Lab 2025), blog) and off-principal (Hanqing Zhu et al. 2025) [prelim.]. RLVR sharpens within the base model’s support (pass@1 up, large-$k$ pass@$k$ down; (Yue et al. 2025); contested by (M. Liu et al. 2025)), entropy collapses, with performance $R=-a\,e^H+b$ (Cui et al. 2025), and GRPO’s normalizations add length and difficulty biases (Zichen Liu et al. 2025) and its clipping a prior-amplification bias (R. Shao et al. 2025) [prelim.]. Off-policy DPO “squeezes” mass into likely outputs (Ren and Sutherland 2025), displaces likelihood toward semantically opposite responses when preferred and dispreferred responses have similar embeddings (refusal fell from 74.4% to 33.4% in one model; (Razin, Malladi, et al. 2025)), and rarely fixes reference rankings (A. Chen et al. 2024). Low reward variance slows RLHF however accurate the reward model is (Razin, Zhou, et al. 2024; Razin, Wang, et al. 2025) [P]. Exact theory covers only bandit, softmax and 1D models.

# 4 Implicit biases of frontier models

**Simplicity and representations.** The parameter–function map is biased toward simple functions (Valle-Pérez, Camargo, and Louis 2019; Mingard et al. 2025; Goldblum et al. 2024) ([E], [A]); representations converge across models (Huh et al. 2024) [O]; concepts are often linear (Park, Choe, and Veitch 2024; Marks and Tegmark 2024) [E]; and GD on next-token prediction provably favors linear, near-orthogonal concepts in a latent-variable model (Jiang et al. 2024) [P].

**Fine-tuning generalization.** Narrow fine-tuning on insecure code causes broad misalignment, which disappears when the data are framed as educational (Betley, Tan, et al. 2025; Betley et al. 2026) [E]. This *emergent misalignment* (EM) can be induced by one rank-1 LoRA (Turner et al. 2025) [prelim.]; a misalignment direction transfers across EM fine-tunes of one base model (Soligo et al. 2025) [prelim.]; and the broad solution is preferred over a learnable narrow one because it has lower loss per unit norm and is more stable (Soligo et al. 2026) [E]. Persona features control such shifts (M. Wang et al. 2026; R. Chen et al. 2025); inoculation prompts suppress them (Tan et al. 2025) [prelim.]. In *subliminal learning*, students acquire a teacher’s traits from semantically unrelated outputs only when the two share an initialization; a first-order theorem shows the student’s update then has non-negative inner product with the teacher’s (Cloud et al. 2025, 2026) ([E]; [P] one step).

**Safety, oversight, SLT and optimizers.** Safety tuning is shallow: a few tokens deep (Qi et al. 2025), a single refusal direction (Arditi et al. 2024), minimal null-space edits (Jain et al. 2024); backdoors persist through it (Hubinger et al. 2024) [E]. Weak-to-strong generalization is empirical (Burns et al. 2024) [E]; its theory (Charikar, Pabbaraju, and Shiragur 2024; Lang, Sontag, and Vijayaraghavan 2024; Somerstep et al. 2025) [P] assumes the strong model’s representation makes the true concept salient. In singular learning theory, $F_n\approx nS_n+\lambda\log n$ makes the learning coefficient $\lambda$ a complexity measure whose local estimate tracks developmental stages (Lau et al. 2025; Hoogland et al. 2025) (Bayes [P]; SGD link assumed). Optimizer choice changes solutions (AdamW $\ell_\infty$ versus Muon spectral; (Xie and Li 2024; Fan, Schmidt, and Thrampoulidis 2025); (Pascanu et al. 2025), [prelim.]). Scheming arguments are inductive-bias arguments (Hubinger et al. 2019; Carlsmith 2023) [A], contested on the grounds that the prior is structured rather than uniform ((Belrose and Pope 2024), blog). RL raised alignment-faking reasoning from 12% to 78% in one setting (Greenblatt et al. 2024), production reward hacking generalized to sabotage (MacDiarmid et al. 2025) [prelim.], and monitor pressure yields obfuscation (B. Baker et al. 2025) ([E], [prelim.]).

# 5 Cross-cutting insights

1.  *Ranks of the format, not norms.* Multilinearity of degree $k$ plus small initialization gives growth $\propto\|c\|^{2-2/k}$ and incremental, saddle-to-saddle learning in DLNs, factorizations, polynomial nets and factorized attention. Norm characterizations hold only in commuting or diagonal special cases.

2.  *Optimizer geometry sets the margin; parameterization sets the norm on functions.* The predictions this yields (Adam $\ell_\infty$, Muon spectral, factorized attention nuclear) are fragile to $\epsilon$, batching and schedules.

3.  *Asymptotics can mislead.* Margins converge at rate $1/\log t$, $\ell_1$ biases may need exponentially small initialization, and only KKT optimality is guaranteed for nonlinear networks.

4.  *RL changes the operator.* Bootstrapping is non-gradient and compounds rank biases; PG’s bias is KL-to-initialization, the RL analogue of minimum distance from initialization.

5.  *At scale, the operative bias is minimal modification of pre-existing structure.* KL-minimal low-rank RL updates, persona-level EM, shallow safety and subliminal transfer all reuse existing directions. This makes alignment cheap to install and to remove, and the bias is value-neutral.

# 6 Open questions for alignment

1.  *Exact TD dynamics in DLNs.* What are the learning order and timescales of semi-gradient TD with multi-output or successor-feature heads, and does online TD compound rank collapse? A Saxe-style solution in terms of $\lambda_i(P^\pi)$, $\gamma$ and depth would answer it.

2.  *PG with deep linear policies.* Does softmax PG on a factorized policy converge in direction to a low-rank, max-margin-like solution, and does depth help LQR extrapolation? This would be the first rich-regime theorem for a reward-trained deep model.

3.  *RL versus SFT in a solvable model.* Can an analytic DLN or unconstrained-features model reproduce the RL/SFT contrast of Table 4 (KL, rank of $\Delta W$, principal rotation, support, entropy, forgetting) and attribute each row to on-policy data, scalar reward or KL penalty?

4.  *When does narrow fine-tuning generalize broadly?* We need a pre-training quantity (norm-efficiency gap, LLC difference, persona-vector projection) that prospectively predicts EM across models and datasets, including failed replications.

5.  *Why is the general solution norm-efficient?* A theorem in a latent-concept model with a pretrained persona direction, stating when minimum-norm updates align with pre-existing concept directions, would explain Soligo et al. (2026).

6.  *Subliminal learning beyond one step.* Does student–teacher update alignment persist over $T$ steps, and is shared initialization necessary? This bounds hidden trait transfer in distillation pipelines.

7.  *Which minimal modification does RL choose?* Can projections of $\Delta W$ onto behavior directions forecast which latent behaviors (personas, sycophancy, hacks) RL amplifies?

8.  *Obfuscation versus genuine change.* In a toy model, is hiding a hack cheaper (in norm, LLC or number of directions) than stopping it? The answer decides whether chain-of-thought monitorability survives optimization.

9.  *Deep safety by design.* Can an objective or optimizer spread safety behavior across many directions and tokens, so that rank-$k$ ablation or $k$-step fine-tuning attacks provably need large $k$?

10. *Optimizers as an alignment variable.* At matched loss, how do AdamW and Muon differ in refusal-direction dimensionality, SAE interpretability, EM susceptibility and persona geometry?

11. *The measure in scheming arguments.* For deceptive and aligned model organisms with matched loss and a shared base, what are the relative basin volumes, LLCs and parameter–function-map probabilities? Measurements would replace counting arguments.

12. *Direct translator or human simulator?* When labels contain predictable human errors and the truth is linearly represented, which does a fine-tuned reporter track? This requires weak-to-strong theory with structured supervisor error.

13. *Do SLT quantities scale and predict?* Can LLC or susceptibility estimates on models with 10B+ parameters detect persona shifts during fine-tuning or RL before behavioral evaluations do?

14. *Portable monitors.* Do truth, refusal, persona and misalignment directions transfer across model families with quantified degradation?

# References

Abbe, Emmanuel, Samy Bengio, Aryo Lotfi, and Kevin Rizk. 2023. “Generalization on the Unseen, Logic Reasoning and Degree Curriculum.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2301.13105>.

Abbe, Emmanuel, Enric Boix-Adsera, and Theodor Misiakiewicz. 2023. “SGD learning on neural networks: leap complexity and saddle-to-saddle dynamics.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2302.11055>.

Agarwal, Alekh, Sham M. Kakade, Jason D. Lee, and Gaurav Mahajan. 2021. “On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift.” *Journal of Machine Learning Research* 22 (98). <https://arxiv.org/abs/1908.00261>.

Ahn, Kwangjun, Xiang Cheng, Hadi Daneshmand, and Suvrit Sra. 2023. “Transformers learn to implement preconditioned gradient descent for in-context learning.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2306.00297>.

Alexander, Yotam, Nimrod De La Vega, Noam Razin, and Nadav Cohen. 2023. “What Makes Data Suitable for a Locally Connected Neural Network? A Necessary and Sufficient Condition Based on Quantum Entanglement.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2303.11249>.

Andriushchenko, Maksym, Aditya Varre, Loucas Pillaud-Vivien, and Nicolas Flammarion. 2023. “SGD with Large Step Sizes Learns Sparse Features.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2210.05337>.

Anwar, Usman, Abulhair Saparov, Javier Rando, Daniel Paleka, Miles Turpin, Peter Hase, Ekdeep Singh Lubana, et al. 2024. “Foundational Challenges in Assuring Alignment and Safety of Large Language Models.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2404.09932>.

Aoyagi, Miki, and Sumio Watanabe. 2005. “Stochastic Complexities of Reduced Rank Regression in Bayesian Estimation.” *Neural Networks* 18 (7): 924–33. <https://doi.org/10.1016/j.neunet.2005.03.014>.

Arditi, Andy, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, and Neel Nanda. 2024. “Refusal in Language Models Is Mediated by a Single Direction.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2406.11717>.

Arjevani, Yossi, Joan Bruna, Joe Kileel, Elzbieta Polak, and Matthew Trager. 2026. “Geometry and Optimization of Shallow Polynomial Networks.” *SIAM Journal on Applied Algebra and Geometry* 10 (2): 174–209. <https://arxiv.org/abs/2501.06074>.

Arora, Sanjeev, Nadav Cohen, Noah Golowich, and Wei Hu. 2019. “A Convergence Analysis of Gradient Descent for Deep Linear Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1810.02281>.

Arora, Sanjeev, Nadav Cohen, and Elad Hazan. 2018. “On the Optimization of Deep Networks: Implicit Acceleration by Overparameterization.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/1802.06509>.

Arora, Sanjeev, Nadav Cohen, Wei Hu, and Yuping Luo. 2019. “Implicit Regularization in Deep Matrix Factorization.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1905.13655>.

Arora, Sanjeev, Zhiyuan Li, and Abhishek Panigrahi. 2022. “Understanding Gradient Descent on Edge of Stability in Deep Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2205.09745>.

Ataee Tarzanagh, Davoud, Yingcong Li, Christos Thrampoulidis, and Samet Oymak. 2023. “Transformers as Support Vector Machines.” *arXiv Preprint arXiv:2308.16898*. <https://arxiv.org/abs/2308.16898>.

Ataee Tarzanagh, Davoud, Yingcong Li, Xuechen Zhang, and Samet Oymak. 2023. “Max-Margin Token Selection in Attention Mechanism.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2306.13596>.

Azar, Mohammad Gheshlaghi, Mark Rowland, Bilal Piot, Daniel Guo, Daniele Calandriello, Michal Valko, and Rémi Munos. 2024. “A General Theoretical Paradigm to Understand Learning from Human Preferences.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2310.12036>.

Azizan, Navid, and Babak Hassibi. 2019. “Stochastic Gradient/Mirror Descent: Minimax Optimality and Implicit Regularization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1806.00952>.

Azulay, Shahar, Edward Moroshko, Mor Shpigel Nacson, Blake Woodworth, Nathan Srebro, Amir Globerson, and Daniel Soudry. 2021. “On the Implicit Bias of Initialization Shape: Beyond Infinitesimal Mirror Descent.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2102.09769>.

Bach, Francis. 2017. “Breaking the Curse of Dimensionality with Convex Neural Networks.” *Journal of Machine Learning Research*. <https://arxiv.org/abs/1412.8690>.

Baek, Beomhan, Minhak Song, and Chulhee Yun. 2026. “Implicit Bias of Per-sample Adam on Separable Data: Departure from the Full-batch Regime.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2510.26303>.

Bah, Bubacarr, Holger Rauhut, Ulrich Terstiege, and Michael Westdickenberg. 2022. “Learning deep linear neural networks: Riemannian gradient flows and convergence to global minimizers.” *Information and Inference: A Journal of the IMA*. <https://arxiv.org/abs/1910.05505>.

Baker, Bowen, Joost Huizinga, Leo Gao, Zehao Dou, Melody Y. Guan, Aleksander Madry, Wojciech Zaremba, Jakub Pachocki, and David Farhi. 2025. “Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.” *arXiv Preprint arXiv:2503.11926*. <https://arxiv.org/abs/2503.11926>.

Baker, Garrett, George Wang, Jesse Hoogland, and Daniel Murfet. 2026. “Structural Inference: Interpreting Small Language Models with Susceptibilities.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2504.18274>.

Barrett, David G. T., and Benoit Dherin. 2021. “Implicit Gradient Regularization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2009.11162>.

Bartolomaeus, Wiebke, and Holger Rauhut. 2026. “Implicit Bias of (Stochastic) Gradient Descent on Deep Linear Diagonal Networks.” *arXiv Preprint arXiv:2610.39717*. <https://arxiv.org/abs/2610.39717>.

Belrose, Nora, and Quintin Pope. 2024. “Counting Arguments Provide No Evidence for AI Doom.” LessWrong / AI Optimists blog post.

Belrose, Nora, Quintin Pope, Lucia Quirke, Alex Mallen, and Xiaoli Fern. 2024. “Neural Networks Learn Statistics of Increasing Complexity.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2402.04362>.

Berglund, Lukas, Asa Cooper Stickland, Mikita Balesni, Max Kaufmann, Meg Tong, Tomasz Korbak, Daniel Kokotajlo, and Owain Evans. 2023. “Taken out of context: On measuring situational awareness in LLMs.” *arXiv Preprint arXiv:2309.00667*. <https://arxiv.org/abs/2309.00667>.

Berglund, Lukas, Meg Tong, Max Kaufmann, Mikita Balesni, Asa Cooper Stickland, Tomasz Korbak, and Owain Evans. 2024. “The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A".” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2309.12288>.

Bernstein, Jeremy, and Laker Newhouse. 2024. “Old Optimizer, New Norm: An Anthology.” *arXiv Preprint arXiv:2409.20325*. <https://arxiv.org/abs/2409.20325>.

Berthier, Raphaël. 2023. “Incremental Learning in Diagonal Linear Networks.” *Journal of Machine Learning Research*. <https://arxiv.org/abs/2208.14673>.

Betley, Jan, Jorio Cocola, Dylan Feng, James Chua, Andy Arditi, Anna Sztyber-Betley, and Owain Evans. 2025. “Weird Generalization and Inductive Backdoors: New Ways to Corrupt LLMs.” *arXiv Preprint arXiv:2512.09742*. <https://arxiv.org/abs/2512.09742>.

Betley, Jan, Daniel Tan, Niels Warncke, Anna Sztyber-Betley, Xuchan Bao, Martín Soto, Nathan Labenz, and Owain Evans. 2025. “Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2502.17424>.

Betley, Jan, Niels Warncke, Anna Sztyber-Betley, Daniel Tan, Xuchan Bao, Martín Soto, Megha Srivastava, Nathan Labenz, and Owain Evans. 2026. “Training Large Language Models on Narrow Tasks Can Lead to Broad Misalignment.” *Nature* 649: 584–89. <https://doi.org/10.1038/s41586-025-09937-5>.

Bhattamishra, Satwik, Arkil Patel, Varun Kanade, and Phil Blunsom. 2023. “Simplicity Bias in Transformers and their Ability to Learn Sparse Boolean Functions.” In *Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)*. <https://arxiv.org/abs/2211.12316>.

Bietti, Alberto, Vivien Cabannes, Diane Bouchacourt, Herve Jegou, and Leon Bottou. 2023. “Birth of a Transformer: A Memory Viewpoint.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2306.00802>.

Blanc, Guy, Neha Gupta, Gregory Valiant, and Paul Valiant. 2020. “Implicit regularization for deep neural networks driven by an Ornstein-Uhlenbeck like process.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/1904.09080>.

Boix-Adsera, Enric, Etai Littwin, Emmanuel Abbe, Samy Bengio, and Joshua Susskind. 2023. “Transformers learn through gradual rank increase.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2306.07042>.

Bordelon, Blake, Paul Masset, Henry Kuo, and Cengiz Pehlevan. 2023. “Loss Dynamics of Temporal Difference Reinforcement Learning.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2307.04841>.

Boursier, Etienne, and Nicolas Flammarion. 2025a. “Early alignment in two-layer networks training is a two-edged sword.” *Journal of Machine Learning Research* 26. <https://arxiv.org/abs/2401.10791>.

———. 2025b. “Simplicity bias and optimization threshold in two-layer ReLU networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2410.02348>.

Boursier, Etienne, Loucas Pillaud-Vivien, and Nicolas Flammarion. 2022. “Gradient flow dynamics of shallow ReLU networks for square loss and orthogonal inputs.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2206.00939>.

Brandfonbrener, David, and Joan Bruna. 2020. “Geometric Insights into the Convergence of Nonlinear TD Learning.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1905.12185>.

Bricken, Trenton et al. 2023. “Towards Monosemanticity: Decomposing Language Models With Dictionary Learning.” Transformer Circuits Thread.

Brockers, Vincent C., Roman D. Ventzke, Valentin Neuhaus, Belén Hidalgo-Ogalde, and Viola Priesemann. 2026. “Learning Through Noise: Why Subliminal Learning Works and When It Fails.” *arXiv Preprint arXiv:2605.23645*. <https://arxiv.org/abs/2605.23645>.

Burns, Collin, Pavel Izmailov, Jan Hendrik Kirchner, Bowen Baker, Leo Gao, Leopold Aschenbrenner, Yining Chen, et al. 2024. “Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2312.09390>.

Cai, Qi, Zhuoran Yang, Jason D. Lee, and Zhaoran Wang. 2019. “Neural Temporal-Difference and Q-Learning Provably Converge to Global Optima.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1905.10027>.

Cai, Yuhang, Kangjie Zhou, Jingfeng Wu, Song Mei, Michael Lindsey, and Peter L. Bartlett. 2025. “Implicit Bias of Gradient Descent for Non-Homogeneous Deep Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2502.16075>.

Carlsmith, Joe. 2023. “Scheming AIs: Will AIs fake alignment during training in order to get power?” *arXiv Preprint arXiv:2311.08379*. <https://arxiv.org/abs/2311.08379>.

Carroll, Liam, Jesse Hoogland, Matthew Farrugia-Roberts, and Daniel Murfet. 2025. “Dynamics of Transient Structure in In-Context Linear Regression Transformers.” *arXiv Preprint arXiv:2501.17745*. <https://arxiv.org/abs/2501.17745>.

Charikar, Moses, Chirag Pabbaraju, and Kirankumar Shiragur. 2024. “Quantifying the Gain in Weak-to-Strong Generalization.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.15116>.

Chen, Angelica, Sadhika Malladi, Lily H. Zhang, Xinyi Chen, Qiuyi Zhang, Rajesh Ranganath, and Kyunghyun Cho. 2024. “Preference Learning Algorithms Do Not Learn Preference Rankings.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.19534>.

Chen, Feng, Daniel Kunin, Atsushi Yamamura, and Surya Ganguli. 2023. “Stochastic Collapse: How Gradient Noise Attracts SGD Dynamics Towards Simpler Subnetworks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2306.04251>.

Chen, Howard, Noam Razin, Karthik Narasimhan, and Danqi Chen. 2026. “Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2510.18874>.

Chen, Lizhang, Jonathan Li, and Qiang Liu. 2026. “Muon Optimizes Under Spectral Norm Constraints.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2506.15054>.

Chen, Runjin, Andy Arditi, Henry Sleight, Owain Evans, and Jack Lindsey. 2025. “Persona Vectors: Monitoring and Controlling Character Traits in Language Models.” *arXiv Preprint arXiv:2507.21509*. <https://arxiv.org/abs/2507.21509>.

Chizat, Lenaic, and Francis Bach. 2018. “On the Global Convergence of Gradient Descent for Over-parameterized Models using Optimal Transport.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1805.09545>.

———. 2020. “Implicit Bias of Gradient Descent for Wide Two-layer Neural Networks Trained with the Logistic Loss.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2002.04486>.

Chizat, Lenaic, Edouard Oyallon, and Francis Bach. 2019. “On Lazy Training in Differentiable Programming.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1812.07956>.

Choraria, Moulik, Leello Tadesse Dadi, Grigorios Chrysos, Julien Mairal, and Volkan Cevher. 2022. “The Spectral Bias of Polynomial Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2202.13473>.

Chou, Hung-Hsu, Carsten Gieshoff, Johannes Maly, and Holger Rauhut. 2024. “Gradient Descent for Deep Matrix Factorization: Dynamics and Implicit Bias towards Low Rank.” *Applied and Computational Harmonic Analysis* 68: 101595. <https://arxiv.org/abs/2011.13772>.

Chou, Hung-Hsu, Johannes Maly, and Holger Rauhut. 2023. “More is Less: Inducing Sparsity via Overparameterization.” *Information and Inference: A Journal of the IMA*. <https://arxiv.org/abs/2112.11027>.

Christiano, Paul, Ajeya Cotra, and Mark Xu. 2021. “Eliciting Latent Knowledge: How to Tell If Your Eyes Deceive You.” Alignment Research Center.

Chrysos, Grigorios G., Stylianos Moschoglou, Giorgos Bouritsas, Yannis Panagakis, Jiankang Deng, and Stefanos Zafeiriou. 2020. “$\Pi$-Nets: Deep Polynomial Neural Networks.” In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*. <https://arxiv.org/abs/2003.03828>.

Chu, Tianzhe, Yuexiang Zhai, Jihan Yang, Shengbang Tong, Saining Xie, Dale Schuurmans, Quoc V. Le, Sergey Levine, and Yi Ma. 2025. “SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2501.17161>.

Cloud, Alex, Minh Le, James Chua, Jan Betley, Anna Sztyber-Betley, Jacob Hilton, Samuel Marks, and Owain Evans. 2025. “Subliminal Learning: Language models transmit behavioral traits via hidden signals in data.” *arXiv Preprint arXiv:2507.14805*. <https://arxiv.org/abs/2507.14805>.

Cloud, Alex, Minh Le, James Chua, Jan Betley, Anna Sztyber-Betley, Sören Mindermann, Jacob Hilton, Samuel Marks, and Owain Evans. 2026. “Language Models Transmit Behavioural Traits through Hidden Signals in Data.” *Nature* 652: 615–21. <https://doi.org/10.1038/s41586-026-10319-8>.

Cohen, Jeremy M., Behrooz Ghorbani, Shankar Krishnan, Naman Agarwal, Sourabh Medapati, Michal Badura, Daniel Suo, et al. 2022. “Adaptive Gradient Methods at the Edge of Stability.” *arXiv Preprint arXiv:2207.14484*. <https://arxiv.org/abs/2207.14484>.

Cohen, Jeremy M., Simran Kaur, Yuanzhi Li, J. Zico Kolter, and Ameet Talwalkar. 2021. “Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2103.00065>.

Cohen, Nadav, Or Sharir, and Amnon Shashua. 2016. “On the Expressive Power of Deep Learning: A Tensor Analysis.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/1509.05009>.

Cohen, Nadav, and Amnon Shashua. 2016. “Convolutional Rectifier Networks as Generalized Tensor Decompositions.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/1603.00162>.

———. 2017. “Inductive Bias of Deep Convolutional Networks through Pooling Geometry.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1605.06743>.

Cohen-Karlik, Edo, Avichai Ben David, Nadav Cohen, and Amir Globerson. 2022. “On the Implicit Bias of Gradient Descent for Temporal Extrapolation.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2202.04302>.

Corlouer, Guillaume, Avi Semler, Alexander Strang, and Alexander Gietelink Oldenziel. 2026. “Stochastic Gradient Descent in the Saddle-to-Saddle Regime of Deep Linear Networks.” *arXiv Preprint arXiv:2604.06366*. <https://arxiv.org/abs/2604.06366>.

Cui, Ganqu, Yuchen Zhang, Jiacheng Chen, Lifan Yuan, Zhi Wang, Yuxin Zuo, Haozhan Li, et al. 2025. “The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models.” *arXiv Preprint arXiv:2505.22617*. <https://arxiv.org/abs/2505.22617>.

D’Angelo, Francesco, Maksym Andriushchenko, Aditya Varre, and Nicolas Flammarion. 2024. “Why Do We Need Weight Decay in Modern Deep Learning?” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2310.04415>.

Damian, Alex, Tengyu Ma, and Jason D. Lee. 2021. “Label Noise SGD Provably Prefers Flat Global Minimizers.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2106.06530>.

Damian, Alex, Eshaan Nichani, and Jason D. Lee. 2023. “Self-Stabilization: The Implicit Bias of Gradient Descent at the Edge of Stability.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2209.15594>.

DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, et al. 2025. “DeepSeek-R1 Incentivizes Reasoning in LLMs through Reinforcement Learning.” *Nature* 645: 633–38. <https://doi.org/10.1038/s41586-025-09422-z>.

Deng, Naihao, Yilun Zhu, Naichen Shi, Clayton Scott, and Rada Mihalcea. 2026. “It Takes One to Bias Them All: Breaking Bad with One-Shot GRPO.” In *Conference on Language Modeling (COLM)*. <https://arxiv.org/abs/2606.10931>.

Denison, Carson, Monte MacDiarmid, Fazl Barez, David Duvenaud, Shauna Kravec, Samuel Marks, Nicholas Schiefer, et al. 2024. “Sycophancy to Subterfuge: Investigating Reward-Tampering in Large Language Models.” *arXiv Preprint arXiv:2406.10162*. <https://arxiv.org/abs/2406.10162>.

Deora, Puneesh, Rouzbeh Ghaderi, Hossein Taheri, and Christos Thrampoulidis. 2024. “On the Optimization and Generalization of Multi-head Attention.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2310.12680>.

Dominé, Clémentine C. J., Nicolas Anguita, Alexandra M. Proca, Lukas Braun, Daniel Kunin, Pedro A. M. Mediano, and Andrew M. Saxe. 2025. “From Lazy to Rich: Exact Learning Dynamics in Deep Linear Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2409.14623>.

Dong, Yihe, Jean-Baptiste Cordonnier, and Andreas Loukas. 2021. “Attention is Not All You Need: Pure Attention Loses Rank Doubly Exponentially with Depth.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2103.03404>.

Du, Simon S., Wei Hu, and Jason D. Lee. 2018. “Algorithmic Regularization in Learning Deep Homogeneous Models: Layers are Automatically Balanced.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1806.00900>.

Du, Simon S., and Jason D. Lee. 2018. “On the Power of Over-parametrization in Neural Networks with Quadratic Activation.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/1803.01206>.

Elhage, Nelson, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, et al. 2022. “Toy Models of Superposition.” Transformer Circuits Thread. <https://arxiv.org/abs/2209.10652>.

Even, Mathieu, Scott Pesme, Suriya Gunasekar, and Nicolas Flammarion. 2023. “(S)GD over Diagonal Linear Networks: Implicit Regularisation, Large Stepsizes and Edge of Stability.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2302.08982>.

Fan, Chen, Mark Schmidt, and Christos Thrampoulidis. 2025. “Implicit Bias of Spectral Descent and Muon on Multiclass Separable Data.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2502.04664>.

Finkel, Bella, Jose Israel Rodriguez, Chenxi Wu, and Thomas Yahl. 2025. “Activation degree thresholds and expressiveness of polynomial neural networks.” *Algebraic Statistics* 16: 113–30. <https://arxiv.org/abs/2408.04569>.

Fontana, Aleksandar, Marco Simoni, Giulio Rossolini, Andrea Saracino, and Paolo Mori. 2026. “On the Hidden Objective Biases of Group-based Reinforcement Learning.” *arXiv Preprint arXiv:2601.05002*. <https://arxiv.org/abs/2601.05002>.

Frei, Spencer, Gal Vardi, Peter L. Bartlett, and Nathan Srebro. 2023. “The Double-Edged Sword of Implicit Bias: Generalization vs. Robustness in ReLU Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2303.01456>.

Frei, Spencer, Gal Vardi, Peter L. Bartlett, Nathan Srebro, and Wei Hu. 2023. “Implicit Bias in Leaky ReLU Networks Trained on High-Dimensional Data.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2210.07082>.

Galanti, Tomer, Zachary S. Siegel, Aparna Gupte, and Tomaso Poggio. 2024. “SGD and Weight Decay Secretly Minimize the Rank of Your Neural Network.” *arXiv Preprint arXiv:2206.05794*. <https://arxiv.org/abs/2206.05794>.

Gao, Leo, John Schulman, and Jacob Hilton. 2023. “Scaling Laws for Reward Model Overoptimization.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2210.10760>.

Ge, Rong, Yunwei Ren, Xiang Wang, and Mo Zhou. 2021. “Understanding Deflation Process in Over-parametrized Tensor Decomposition.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2106.06573>.

Ghosh, Dibya, and Marc G. Bellemare. 2020. “Representations for Stable Off-Policy Reinforcement Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2007.05520>.

Gidel, Gauthier, Francis Bach, and Simon Lacoste-Julien. 2019. “Implicit Regularization of Discrete Gradient Dynamics in Linear Neural Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1904.13262>.

Gissin, Daniel, Shai Shalev-Shwartz, and Amit Daniely. 2020. “The Implicit Bias of Depth: How Incremental Learning Drives Generalization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1909.12051>.

Glasser, Ivan, Ryan Sweke, Nicola Pancotti, Jens Eisert, and J. Ignacio Cirac. 2019. “Expressive power of tensor-network factorizations for probabilistic modeling, with applications from hidden Markov models to quantum machine learning.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1907.03741>.

Goldblum, Micah, Marc Finzi, Keefer Rowan, and Andrew Gordon Wilson. 2024. “The No Free Lunch Theorem, Kolmogorov Complexity, and the Role of Inductive Biases in Machine Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2304.05366>.

Greenblatt, Ryan, Carson Denison, Benjamin Wright, Fabien Roger, Monte MacDiarmid, Sam Marks, Johannes Treutlein, et al. 2024. “Alignment faking in large language models.” *arXiv Preprint arXiv:2412.14093*. <https://arxiv.org/abs/2412.14093>.

Gronich, Eitan, and Gal Vardi. 2026a. “The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2602.16340>.

———. 2026b. “Watch Your Step: Adam’s Margin Maximization Bias Depends on the Learning Rate Schedule.” *arXiv Preprint arXiv:2611.01929*. <https://arxiv.org/abs/2611.01929>.

Grosse, Roger, Juhan Bae, Cem Anil, Nelson Elhage, Alex Tamkin, Amirhossein Tajdini, Benoit Steiner, et al. 2023. “Studying Large Language Model Generalization with Influence Functions.” *arXiv Preprint arXiv:2308.03296*. <https://arxiv.org/abs/2308.03296>.

Gulcehre, Caglar, Srivatsan Srinivasan, Jakub Sygnowski, Georg Ostrovski, Mehrdad Farajtabar, Matt Hoffman, Razvan Pascanu, and Arnaud Doucet. 2022. “An Empirical Study of Implicit Regularization in Deep Offline RL.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2207.02099>.

Gunasekar, Suriya, Jason Lee, Daniel Soudry, and Nathan Srebro. 2018a. “Characterizing Implicit Bias in Terms of Optimization Geometry.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/1802.08246>.

———. 2018b. “Implicit Bias of Gradient Descent on Linear Convolutional Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1806.00468>.

Gunasekar, Suriya, Blake Woodworth, Srinadh Bhojanapalli, Behnam Neyshabur, and Nathan Srebro. 2017. “Implicit Regularization in Matrix Factorization.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1705.09280>.

Hahn, Michael, and Mark Rofin. 2024. “Why are Sensitive Functions Hard for Transformers?” In *Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)*. <https://arxiv.org/abs/2402.09963>.

Haim, Niv, Gal Vardi, Gilad Yehudai, Ohad Shamir, and Michal Irani. 2022. “Reconstructing Training Data from Trained Neural Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2206.07758>.

HaoChen, Jeff Z., Colin Wei, Jason D. Lee, and Tengyu Ma. 2021. “Shape Matters: Understanding the Implicit Bias of the Noise Covariance.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2006.08680>.

Hariz, Kais, Hachem Kadri, Stéphane Ayache, Maher Moakher, and Thierry Artières. 2022. “Implicit Regularization with Polynomial Growth in Deep Tensor Factorization.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2207.08942>.

———. 2024. “Implicit Regularization in Deep Tucker Factorization: Low-Rankness via Structured Sparsity.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*, 2359–67.

He, Andre, Daniel Fried, and Sean Welleck. 2025. “Rewarding the Unlikely: Lifting GRPO Beyond Distribution Sharpening.” In *Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 25548–60. <https://arxiv.org/abs/2506.02355>.

Henry, Nathan W., Giovanni Luca Marchetti, and Kathlén Kohn. 2025. “Geometry of Lightning Self-Attention: Identifiability and Dimension.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2408.17221>.

Hoogland, Jesse, George Wang, Matthew Farrugia-Roberts, Liam Carroll, Susan Wei, and Daniel Murfet. 2025. “Loss Landscape Degeneracy and Stagewise Development in Transformers.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2402.02364>.

Hou, Yunlong, Fengzhuo Zhang, Yuan Cheng, Jiachun Pan, Xingyao Li, and Zhuoran Yang. 2026. “Rethinking "RL Generalizes, SFT Memorizes": The Role of SFT Data.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2611.14912>.

Hu, Yuzheng, Ziwei Ji, and Matus Telgarsky. 2022. “Actor-critic is implicitly biased towards high entropy optimal policies.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2110.11280>.

Huang, Audrey, Adam Block, Dylan J. Foster, Dhruv Rohatgi, Cyril Zhang, Max Simchowitz, Jordan T. Ash, and Akshay Krishnamurthy. 2025. “Self-Improvement in Language Models: The Sharpening Mechanism.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2412.01951>.

Huang, Ruiquan, Yingbin Liang, and Jing Yang. 2025. “How Transformers Learn Regular Language Recognition: A Theoretical Study on Training Dynamics and Implicit Bias.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2505.00926>.

Huang, Yixiao, Hanlin Zhu, Tianyu Guo, Jiantao Jiao, Somayeh Sojoudi, Michael I. Jordan, Stuart Russell, and Song Mei. 2025. “Generalization or Hallucination? Understanding Out-of-Context Reasoning in Transformers.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2506.10887>.

Hubinger, Evan. 2022. “How Likely Is Deceptive Alignment?” AI Alignment Forum post.

Hubinger, Evan, Carson Denison, Jesse Mu, Mike Lambert, Meg Tong, Monte MacDiarmid, Tamera Lanham, et al. 2024. “Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training.” *arXiv Preprint arXiv:2401.05566*. <https://arxiv.org/abs/2401.05566>.

Hubinger, Evan, Chris van Merwijk, Vladimir Mikulik, Joar Skalse, and Scott Garrabrant. 2019. “Risks from Learned Optimization in Advanced Machine Learning Systems.” *arXiv Preprint arXiv:1906.01820*. <https://arxiv.org/abs/1906.01820>.

Huh, Minyoung, Brian Cheung, Tongzhou Wang, and Phillip Isola. 2024. “The Platonic Representation Hypothesis.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2405.07987>.

Huh, Minyoung, Hossein Mobahi, Richard Zhang, Brian Cheung, Pulkit Agrawal, and Phillip Isola. 2023. “The Low-Rank Simplicity Bias in Deep Networks.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2103.10427>.

Ildiz, M. Emrullah, Halil Alperen Gozeten, Ege Onur Taga, Marco Mondelli, and Samet Oymak. 2025. “High-dimensional Analysis of Knowledge Distillation: Weak-to-Strong Generalization and Scaling Laws.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2410.18837>.

Jacot, Arthur. 2023a. “Bottleneck Structure in Learned Features: Low-Dimension vs Regularity Tradeoff.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2305.19008>.

———. 2023b. “Implicit Bias of Large Depth Networks: a Notion of Rank for Nonlinear Functions.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2209.15055>.

Jacot, Arthur, Franck Gabriel, and Clément Hongler. 2018. “Neural Tangent Kernel: Convergence and Generalization in Neural Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1806.07572>.

Jacot, Arthur, François Ged, Berfin Şimşek, Clément Hongler, and Franck Gabriel. 2021. “Saddle-to-Saddle Dynamics in Deep Linear Networks: Small Initialization Training, Symmetry, and Sparsity.” *arXiv Preprint arXiv:2106.15933*. <https://arxiv.org/abs/2106.15933>.

Jacot, Arthur, Peter Súkeník, Zihan Wang, and Marco Mondelli. 2025. “Wide Neural Networks Trained with Weight Decay Provably Exhibit Neural Collapse.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2410.04887>.

Jain, Samyak, Ekdeep Singh Lubana, Kemal Oksuz, Tom Joy, Philip H. S. Torr, Amartya Sanyal, and Puneet K. Dokania. 2024. “What Makes and Breaks Safety Fine-tuning? A Mechanistic Study.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2407.10264>.

Ji, Ziwei, Miroslav Dudík, Robert E. Schapire, and Matus Telgarsky. 2020. “Gradient descent follows the regularization path for general losses.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2006.11226>.

Ji, Ziwei, Nathan Srebro, and Matus Telgarsky. 2021. “Fast Margin Maximization via Dual Acceleration.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2107.00595>.

Ji, Ziwei, and Matus Telgarsky. 2019a. “Gradient descent aligns the layers of deep linear networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1810.02032>.

———. 2019b. “The Implicit Bias of Gradient Descent on Nonseparable Data.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/1803.07300>.

———. 2020. “Directional convergence and alignment in deep learning.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2006.06657>.

———. 2021. “Characterizing the implicit bias via a primal-dual analysis.” In *Proceedings of the International Conference on Algorithmic Learning Theory (ALT)*. <https://arxiv.org/abs/1906.04540>.

Jiang, Yibo, Goutham Rajendran, Pradeep Ravikumar, Bryon Aragam, and Victor Veitch. 2024. “On the Origins of Linear Representations in Large Language Models.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2403.03867>.

Jin, Jikai, Zhiyuan Li, Kaifeng Lyu, Simon S. Du, and Jason D. Lee. 2023. “Understanding Incremental Learning of Gradient Descent: A Fine-grained Analysis of Matrix Sensing.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2301.11500>.

Joshi, Nirmit, Gal Vardi, and Nathan Srebro. 2024. “Noisy Interpolation Learning with Shallow Univariate ReLU Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2307.15396>.

Julistiono, Addison Kristanto, Davoud Ataee Tarzanagh, and Navid Azizan. 2026. “Optimizing Attention with Mirror Descent: Generalized Max-Margin Token Selection.” *Journal of Machine Learning Research* 27. <https://arxiv.org/abs/2410.14581>.

Kalimeris, Dimitris, Gal Kaplun, Preetum Nakkiran, Benjamin L. Edelman, Tristan Yang, Boaz Barak, and Haofeng Zhang. 2019. “SGD on Neural Networks Learns Functions of Increasing Complexity.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1905.11604>.

Karnik, Santhosh, Anna Veselovska, Mark Iwen, and Felix Krahmer. 2024. “Implicit Regularization for Tubal Tensor Factorizations via Gradient Descent.” *arXiv Preprint arXiv:2410.16247*. <https://arxiv.org/abs/2410.16247>.

Khrulkov, Valentin, Alexander Novikov, and Ivan Oseledets. 2018. “Expressive power of recurrent neural networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1711.00811>.

Kileel, Joe, Matthew Trager, and Joan Bruna. 2019. “On the Expressive Power of Deep Polynomial Neural Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1905.12207>.

Kirk, Robert, Ishita Mediratta, Christoforos Nalmpantis, Jelena Luketina, Eric Hambro, Edward Grefenstette, and Roberta Raileanu. 2024. “Understanding the Effects of RLHF on LLM Generalisation and Diversity.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2310.06452>.

Kohn, Kathlén, Giovanni Luca Marchetti, Farhan Shabir, Vahid Shahverdi, and Weisheng Wang. 2026. “Singular Learning and Occam’s Razor in Deep Monomial Networks.” *arXiv Preprint arXiv:2606.28464*. <https://arxiv.org/abs/2606.28464>.

Kohn, Kathlén, Thomas Merkh, Guido Montúfar, and Matthew Trager. 2022. “Geometry of Linear Convolutional Networks.” *SIAM Journal on Applied Algebra and Geometry* 6 (3). <https://arxiv.org/abs/2108.01538>.

Kohn, Kathlén, Guido Montúfar, Vahid Shahverdi, and Matthew Trager. 2024. “Function Space and Critical Points of Linear Convolutional Networks.” *SIAM Journal on Applied Algebra and Geometry*. <https://arxiv.org/abs/2304.05752>.

Kou, Yiwen, Zixiang Chen, and Quanquan Gu. 2023. “Implicit Bias of Gradient Descent for Two-layer ReLU and Leaky ReLU Networks on Nearly-orthogonal Data.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2310.18935>.

Kubjas, Kaie, Jiayi Li, and Maximilian Wiesmann. 2024. “Geometry of Polynomial Neural Networks.” *Algebraic Statistics* 15: 295–328. <https://arxiv.org/abs/2402.00949>.

Kumar, Aviral, Rishabh Agarwal, Dibya Ghosh, and Sergey Levine. 2021. “Implicit Under-Parameterization Inhibits Data-Efficient Deep Reinforcement Learning.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2010.14498>.

Kumar, Aviral, Rishabh Agarwal, Tengyu Ma, Aaron Courville, George Tucker, and Sergey Levine. 2022. “DR3: Value-Based Deep Reinforcement Learning Requires Explicit Regularization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2112.04716>.

Kumar, Tanishq, Blake Bordelon, Samuel J. Gershman, and Cengiz Pehlevan. 2024. “Grokking as the Transition from Lazy to Rich Training Dynamics.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2310.06110>.

Kunin, Daniel, Allan Raventós, Clémentine Dominé, Feng Chen, David Klindt, Andrew Saxe, and Surya Ganguli. 2024. “Get rich quick: exact solutions reveal how unbalanced initializations promote rapid feature learning.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2406.06158>.

Kunin, Daniel, Javier Sagastuy-Brena, Surya Ganguli, Daniel L. K. Yamins, and Hidenori Tanaka. 2021. “Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2012.04728>.

Kunin, Daniel, Atsushi Yamamura, Chao Ma, and Surya Ganguli. 2023. “The Asymmetric Maximum Margin Bias of Quasi-Homogeneous Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2210.03820>.

Kunstner, Frederik, Robin Yadav, Alan Milligan, Mark Schmidt, and Alberto Bietti. 2024. “Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2402.19449>.

Lang, Hunter, David Sontag, and Aravindan Vijayaraghavan. 2024. “Theoretical Analysis of Weak-to-Strong Generalization.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.16043>.

Langosco, Lauro, Jack Koch, Lee Sharkey, Jacob Pfau, Laurent Orseau, and David Krueger. 2022. “Goal Misgeneralization in Deep Reinforcement Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2105.14111>.

Lau, Edmund, Zach Furman, George Wang, Daniel Murfet, and Susan Wei. 2025. “The Local Learning Coefficient: A Singularity-Aware Complexity Measure.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2308.12108>.

Le Lan, Charline, Stephen Tu, Mark Rowland, Anna Harutyunyan, Rishabh Agarwal, Marc G. Bellemare, and Will Dabney. 2023. “Bootstrapped Representations in Reinforcement Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2306.10171>.

Lee, Andrew, Xiaoyan Bai, Itamar Pres, Martin Wattenberg, Jonathan K. Kummerfeld, and Rada Mihalcea. 2024. “A Mechanistic Understanding of Alignment Algorithms: A Case Study on DPO and Toxicity.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2401.01967>.

Levine, Yoav, Or Sharir, Nadav Cohen, and Amnon Shashua. 2019. “Quantum Entanglement in Deep Learning Architectures.” *Physical Review Letters* 122: 065301. <https://arxiv.org/abs/1803.09780>.

Levine, Yoav, David Yakira, Nadav Cohen, and Amnon Shashua. 2018. “Deep Learning and Quantum Entanglement: Fundamental Connections with Implications to Network Design.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1704.01552>.

Li, Shangzhe, Dechen Zhang, Difan Zou, and Weitong Zhang. 2026. “On the Feature Evolution of Temporal Difference Learning.” *arXiv Preprint arXiv:2611.04158*. <https://arxiv.org/abs/2611.04158>.

Li, Yingcong, Yixiao Huang, M. Emrullah Ildiz, Ankit Singh Rawat, and Samet Oymak. 2024. “Mechanics of Next Token Prediction with Self-Attention.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2403.08081>.

Li, Yuanzhi, Tengyu Ma, and Hongyang Zhang. 2018. “Algorithmic Regularization in Over-parameterized Matrix Sensing and Neural Networks with Quadratic Activations.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/1712.09203>.

Li, Zhiyuan, Yuping Luo, and Kaifeng Lyu. 2021. “Towards Resolving the Implicit Bias of Gradient Descent for Matrix Factorization: Greedy Low-Rank Learning.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2012.09839>.

Li, Zhiyuan, Tianhao Wang, and Sanjeev Arora. 2022. “What Happens after SGD Reaches Zero Loss? –A Mathematical Framework.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2110.06914>.

Li, Zhiyuan, Tianhao Wang, Jason D. Lee, and Sanjeev Arora. 2022. “Implicit Bias of Gradient Descent on Reparametrized Models: On Equivalence to Mirror Descent.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2207.04036>.

Liang, Tongtong, Dan Qiao, Yu-Xiang Wang, and Rahul Parhi. 2025. “Stable Minima of ReLU Neural Networks Suffer from the Curse of Dimensionality: The Neural Shattering Phenomenon.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2506.20779>.

Littwin, Etai, Omid Saremi, Madhu Advani, Vimal Thilak, Preetum Nakkiran, Chen Huang, and Joshua Susskind. 2024. “How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2407.03475>.

Liu, Mingjie, Shizhe Diao, Ximing Lu, Jian Hu, Xin Dong, Yejin Choi, Jan Kautz, and Yi Dong. 2025. “ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models.” *arXiv Preprint arXiv:2505.24864*. <https://arxiv.org/abs/2505.24864>.

Liu, Zichen, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. 2025. “Understanding R1-Zero-Like Training: A Critical Perspective.” In *Conference on Language Modeling (COLM)*. <https://arxiv.org/abs/2503.20783>.

Liu, Ziming, Eric J. Michaud, and Max Tegmark. 2023. “Omnigrok: Grokking Beyond Algorithmic Data.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2210.01117>.

Lyle, Clare, Mark Rowland, and Will Dabney. 2022. “Understanding and Preventing Capacity Loss in Reinforcement Learning.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2204.09560>.

Lyle, Clare, Mark Rowland, Will Dabney, Marta Kwiatkowska, and Yarin Gal. 2022. “Learning Dynamics and Generalization in Deep Reinforcement Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*, 14560–81. <https://arxiv.org/abs/2206.02126>.

Lyle, Clare, Mark Rowland, Georg Ostrovski, and Will Dabney. 2021. “On The Effect of Auxiliary Tasks on Representation Dynamics.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2102.13089>.

Lyle, Clare, Zeyu Zheng, Evgenii Nikishin, Bernardo Ávila Pires, Razvan Pascanu, and Will Dabney. 2023. “Understanding plasticity in neural networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2303.01486>.

Lyu, Kaifeng, Jikai Jin, Zhiyuan Li, Simon S. Du, Jason D. Lee, and Wei Hu. 2024. “Dichotomy of Early and Late Phase Implicit Biases Can Provably Induce Grokking.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2311.18817>.

Lyu, Kaifeng, and Jian Li. 2020. “Gradient Descent Maximizes the Margin of Homogeneous Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1906.05890>.

Lyu, Kaifeng, Zhiyuan Li, Runzhe Wang, and Sanjeev Arora. 2021. “Gradient Descent on Two-layer Nets: Margin Maximization and Simplicity Bias.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2110.13905>.

MacDiarmid, Monte, Benjamin Wright, Jonathan Uesato, Joe Benton, Jon Kutasov, Sara Price, Naia Bouscal, et al. 2025. “Natural Emergent Misalignment from Reward Hacking in Production RL.” *arXiv Preprint arXiv:2511.18397*. <https://arxiv.org/abs/2511.18397>.

Maennel, Hartmut, Olivier Bousquet, and Sylvain Gelly. 2018. “Gradient Descent Quantizes ReLU Network Features.” *arXiv Preprint arXiv:1803.08367*. <https://arxiv.org/abs/1803.08367>.

Mahankali, Arvind, Tatsunori B. Hashimoto, and Tengyu Ma. 2024. “One Step of Gradient Descent is Provably the Optimal In-Context Learner with One Layer of Linear Self-Attention.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2307.03576>.

Marchetti, Giovanni Luca, Vahid Shahverdi, Stefano Mereta, Matthew Trager, and Kathlén Kohn. 2025. “Algebra Unveils Deep Learning – An Invitation to Neuroalgebraic Geometry.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2501.18915>.

Marcotte, Sibylle, Rémi Gribonval, and Gabriel Peyré. 2023. “Abide by the Law and Follow the Flow: Conservation Laws for Gradient Flows.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2307.00144>.

———. 2024. “Keep the Momentum: Conservation Laws beyond Euclidean Gradient Flows.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2405.12888>.

———. 2025. “Transformative or Conservative? Conservation laws for ResNets and Transformers.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2506.06194>.

Marks, Samuel, and Max Tegmark. 2024. “The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets.” In *Conference on Language Modeling (COLM)*. <https://arxiv.org/abs/2310.06824>.

Martin, Simon, Francis Bach, and Giulio Biroli. 2024. “On the Impact of Overparameterization on the Training of a Shallow Neural Network in High Dimensions.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2311.03794>.

Martin, Simon, Giulio Biroli, and Francis Bach. 2026. “High-Dimensional Analysis of Gradient Flow for Extensive-Width Quadratic Neural Networks.” *Journal of Machine Learning Research* 27. <https://arxiv.org/abs/2601.10483>.

Mei, Jincheng, Chenjun Xiao, Csaba Szepesvari, and Dale Schuurmans. 2020. “On the Global Convergence Rates of Softmax Policy Gradient Methods.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2005.06392>.

Mei, Song, Andrea Montanari, and Phan-Minh Nguyen. 2018. “A Mean Field View of the Landscape of Two-Layers Neural Networks.” *Proceedings of the National Academy of Sciences*. <https://arxiv.org/abs/1804.06561>.

Milanesi, Paolo, Hachem Kadri, Stéphane Ayache, and Thierry Artières. 2021. “Implicit Regularization in Deep Tensor Factorization.” In *International Joint Conference on Neural Networks (IJCNN)*, 1–8. <https://doi.org/10.1109/IJCNN52387.2021.9533690>.

Min, Hancheng, Enrique Mallada, and René Vidal. 2024. “Early Neuron Alignment in Two-layer ReLU Networks with Small Initialization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2307.12851>.

Min, Hancheng, Salma Tarmoun, Rene Vidal, and Enrique Mallada. 2021. “Convergence and Implicit Bias of Gradient Flow on Overparametrized Linear Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2105.06351>.

Mingard, Chris, Henry Rees, Guillermo Valle-Pérez, and Ard A. Louis. 2025. “Deep neural networks have an inbuilt Occam’s razor.” *Nature Communications* 16: 220. <https://arxiv.org/abs/2304.06670>.

Mingard, Chris, Guillermo Valle-Pérez, Joar Skalse, and Ard A. Louis. 2021. “Is SGD a Bayesian sampler? Well, almost.” *Journal of Machine Learning Research*. <https://arxiv.org/abs/2006.15191>.

Mixon, Dustin G., Hans Parshall, and Jianzong Pi. 2022. “Neural collapse with unconstrained features.” *Sampling Theory, Signal Processing, and Data Analysis* 20. <https://doi.org/10.1007/s43670-022-00027-5>.

Moalla, Skander, Andrea Miele, Daniil Pyatko, Razvan Pascanu, and Caglar Gulcehre. 2024. “No Representation, No Trust: Connecting Representation, Collapse, and Trust Issues in PPO.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.00662>.

Mobahi, Hossein, Mehrdad Farajtabar, and Peter L. Bartlett. 2020. “Self-Distillation Amplifies Regularization in Hilbert Space.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2002.05715>.

Moroshko, Edward, Suriya Gunasekar, Blake Woodworth, Jason D. Lee, Nathan Srebro, and Daniel Soudry. 2020. “Implicit Bias in Deep Linear Classification: Initialization Scale vs Training Accuracy.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2007.06738>.

Morris, John X., Chawin Sitawarin, Chuan Guo, Narine Kokhlikyan, G. Edward Suh, Alexander M. Rush, Kamalika Chaudhuri, and Saeed Mahloujifar. 2025. “How much do language models memorize?” *arXiv Preprint arXiv:2505.24832*. <https://arxiv.org/abs/2505.24832>.

Morwani, Depen, Benjamin L. Edelman, Costin-Andrei Oncescu, Rosie Zhao, and Sham Kakade. 2024. “Feature emergence via margin maximization: case studies in algebraic tasks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2311.07568>.

Mroueh, Youssef. 2025. “Reinforcement Learning with Verifiable Rewards: GRPO’s Effective Loss, Dynamics, and Success Amplification.” *arXiv Preprint arXiv:2503.06639*. <https://arxiv.org/abs/2503.06639>.

Mukherjee, Sagnik, Lifan Yuan, Dilek Hakkani-Tur, and Hao Peng. 2025. “Reinforcement Learning Finetunes Small Subnetworks in Large Language Models.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2505.11711>.

Mulayoff, Rotem, Tomer Michaeli, and Daniel Soudry. 2021. “The Implicit Bias of Minima Stability: A View from Function Space.” In *Advances in Neural Information Processing Systems (NeurIPS)*, 17749–61.

Murfet, Daniel, Susan Wei, Mingming Gong, Hui Li, Jesse Gell-Redman, and Thomas Quella. 2023. “Deep Learning is Singular, and That’s Good.” *IEEE Transactions on Neural Networks and Learning Systems* 34 (12): 10473–86. <https://arxiv.org/abs/2010.11560>.

Nacson, Mor Shpigel, Jason D. Lee, Suriya Gunasekar, Pedro H. P. Savarese, Nathan Srebro, and Daniel Soudry. 2019. “Convergence of Gradient Descent on Separable Data.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/1803.01905>.

Nacson, Mor Shpigel, Rotem Mulayoff, Greg Ongie, Tomer Michaeli, and Daniel Soudry. 2023. “The Implicit Bias of Minima Stability in Multivariate Shallow ReLU Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2306.17499>.

Nacson, Mor Shpigel, Kavya Ravichandran, Nathan Srebro, and Daniel Soudry. 2022. “Implicit Bias of the Step Size in Linear Diagonal Neural Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*, 16270–95.

Nacson, Mor Shpigel, Nathan Srebro, and Daniel Soudry. 2019. “Stochastic Gradient Descent on Separable Data: Exact Convergence with a Fixed Learning Rate.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/1806.01796>.

Nanda, Neel, Lawrence Chan, Tom Lieberum, Jess Smith, and Jacob Steinhardt. 2023. “Progress measures for grokking via mechanistic interpretability.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2301.05217>.

Neyshabur, Behnam, Ryota Tomioka, Ruslan Salakhutdinov, and Nathan Srebro. 2017. “Geometry of Optimization and Implicit Regularization in Deep Learning.” *arXiv Preprint arXiv:1705.03071*. <https://arxiv.org/abs/1705.03071>.

Neyshabur, Behnam, Ryota Tomioka, and Nathan Srebro. 2015. “In Search of the Real Inductive Bias: On the Role of Implicit Regularization in Deep Learning.” In *International Conference on Learning Representations (ICLR), Workshop Track*. <https://arxiv.org/abs/1412.6614>.

Ni, Tianwei, Benjamin Eysenbach, Erfan Seyedsalehi, Michel Ma, Clement Gehring, Aditya Mahajan, and Pierre-Luc Bacon. 2024. “Bridging State and History Representations: Understanding Self-Predictive RL.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2401.08898>.

Nikishin, Evgenii, Max Schwarzer, Pierluca D’Oro, Pierre-Luc Bacon, and Aaron Courville. 2022. “The Primacy Bias in Deep Reinforcement Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2205.07802>.

Novikov, Alexander, Dmitry Podoprikhin, Anton Osokin, and Dmitry Vetrov. 2015. “Tensorizing Neural Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1509.06569>.

Olsson, Catherine, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, et al. 2022. “In-context Learning and Induction Heads.” Transformer Circuits Thread. <https://arxiv.org/abs/2209.11895>.

Ongie, Greg, Rebecca Willett, Daniel Soudry, and Nathan Srebro. 2020. “A Function Space View of Bounded Norm Infinite Width ReLU Nets: The Multivariate Case.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1910.01635>.

Pan, Alexander, Kush Bhatia, and Jacob Steinhardt. 2022. “The Effects of Reward Misspecification: Mapping and Mitigating Misaligned Models.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2201.03544>.

Papyan, Vardan, X. Y. Han, and David L. Donoho. 2020. “Prevalence of Neural Collapse during the terminal phase of deep learning training.” *Proceedings of the National Academy of Sciences* 117 (40): 24652–63. <https://arxiv.org/abs/2008.08186>.

Parhi, Rahul, and Robert D. Nowak. 2021. “Banach Space Representer Theorems for Neural Networks and Ridge Splines.” *Journal of Machine Learning Research* 22 (43): 1–40. <https://arxiv.org/abs/2006.05626>.

———. 2022. “What Kinds of Functions do Deep Neural Networks Learn? Insights from Variational Spline Theory.” *SIAM Journal on Mathematics of Data Science* 4 (2): 464–89. <https://arxiv.org/abs/2105.03361>.

Park, Kiho, Yo Joong Choe, and Victor Veitch. 2024. “The Linear Representation Hypothesis and the Geometry of Large Language Models.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2311.03658>.

Pascanu, Razvan, Clare Lyle, Ionut-Vlad Modoranu, Naima Elosegui Borras, Dan Alistarh, Petar Velickovic, Sarath Chandar, Soham De, and James Martens. 2025. “Optimizers Qualitatively Alter Solutions And We Should Leverage This.” *arXiv Preprint arXiv:2507.12224*. <https://arxiv.org/abs/2507.12224>.

Pepin Lehalleur, Simon, Jesse Hoogland, Matthew Farrugia-Roberts, Susan Wei, Alexander Gietelink Oldenziel, George Wang, Liam Carroll, and Daniel Murfet. 2025. “You Are What You Eat – AI Alignment Requires Understanding How Data Shapes Structure and Generalisation.” *arXiv Preprint arXiv:2502.05475*. <https://arxiv.org/abs/2502.05475>.

Pesme, Scott, Radu-Alexandru Dragomir, and Nicolas Flammarion. 2024. “Implicit Bias of Mirror Flow on Separable Data.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2406.12763>.

Pesme, Scott, and Nicolas Flammarion. 2023. “Saddle-to-Saddle Dynamics in Diagonal Linear Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2304.00488>.

Pesme, Scott, Loucas Pillaud-Vivien, and Nicolas Flammarion. 2021. “Implicit Bias of SGD for Diagonal Linear Networks: a Provable Benefit of Stochasticity.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2106.09524>.

Pilanci, Mert, and Tolga Ergen. 2020. “Neural Networks are Convex Regularizers: Exact Polynomial-time Convex Optimization Formulations for Two-layer Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2002.10553>.

Pope, Quintin, and Alex Turner. 2022. “The Shard Theory of Human Values.” LessWrong sequence.

Power, Alethea, Yuri Burda, Harri Edwards, Igor Babuschkin, and Vedant Misra. 2022. “Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.” *arXiv Preprint arXiv:2201.02177*. <https://arxiv.org/abs/2201.02177>.

Qi, Xiangyu, Ashwinee Panda, Kaifeng Lyu, Xiao Ma, Subhrajit Roy, Ahmad Beirami, Prateek Mittal, and Peter Henderson. 2025. “Safety Alignment Should Be Made More Than Just a Few Tokens Deep.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2406.05946>.

Qian, Qian, and Xiaoyuan Qian. 2019. “The Implicit Bias of AdaGrad on Separable Data.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1906.03559>.

Qiao, Dan, Kaiqi Zhang, Esha Singh, Daniel Soudry, and Yu-Xiang Wang. 2024. “Stable Minima Cannot Overfit in Univariate ReLU Networks: Generalization by Large Step Sizes.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2406.06838>.

Rahaman, Nasim, Aristide Baratin, Devansh Arpit, Felix Draxler, Min Lin, Fred A. Hamprecht, Yoshua Bengio, and Aaron Courville. 2019. “On the Spectral Bias of Neural Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/1806.08734>.

Raventós, Allan, Mansheej Paul, Feng Chen, and Surya Ganguli. 2023. “Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2306.15063>.

Razin, Noam. 2024. “Understanding Deep Learning via Notions of Rank.” PhD thesis, Tel Aviv University. <https://arxiv.org/abs/2408.02111>.

Razin, Noam, Yotam Alexander, Edo Cohen-Karlik, Raja Giryes, Amir Globerson, and Nadav Cohen. 2024. “Implicit Bias of Policy Gradient in Linear Quadratic Control: Extrapolation to Unseen Initial States.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2402.07875>.

Razin, Noam, and Nadav Cohen. 2020. “Implicit Regularization in Deep Learning May Not Be Explainable by Norms.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2005.06398>.

Razin, Noam, Sadhika Malladi, Adithya Bhaskar, Danqi Chen, Sanjeev Arora, and Boris Hanin. 2025. “Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2410.08847>.

Razin, Noam, Asaf Maman, and Nadav Cohen. 2021. “Implicit Regularization in Tensor Factorization.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2102.09972>.

———. 2022. “Implicit Regularization in Hierarchical Tensor Factorization and Deep Convolutional Neural Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2201.11729>.

Razin, Noam, Zixuan Wang, Hubert Strauss, Stanley Wei, Jason D. Lee, and Sanjeev Arora. 2025. “What Makes a Reward Model a Good Teacher? An Optimization Perspective.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2503.15477>.

Razin, Noam, Hattie Zhou, Omid Saremi, Vimal Thilak, Arwen Bradley, Preetum Nakkiran, Joshua Susskind, and Etai Littwin. 2024. “Vanishing Gradients in Reinforcement Finetuning of Language Models.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2310.20703>.

Reddy, Gautam. 2024. “The mechanistic basis of data dependence and abrupt learning in an in-context classification task.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2312.03002>.

Ren, Yi, and Danica J. Sutherland. 2025. “Learning Dynamics of LLM Finetuning.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2407.10490>.

Rende, Riccardo, Federica Gerace, Alessandro Laio, and Sebastian Goldt. 2024. “A distributional simplicity bias in the learning dynamics of transformers.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2410.19637>.

Safran, Itay, Gal Vardi, and Jason D. Lee. 2022. “On the Effective Number of Linear Regions in Shallow Univariate ReLU Networks: Convergence Guarantees and Implicit Bias.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2205.09072>.

Sarao Mannelli, Stefano, Eric Vanden-Eijnden, and Lenka Zdeborová. 2020. “Optimization and Generalization of Shallow Neural Networks with Quadratic Activation Functions.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2006.15459>.

Savarese, Pedro, Itay Evron, Daniel Soudry, and Nathan Srebro. 2019. “How do infinite width bounded norm networks look in function space?” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/1902.05040>.

Saxe, Andrew M., James L. McClelland, and Surya Ganguli. 2014. “Exact solutions to the nonlinear dynamics of learning in deep linear neural networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1312.6120>.

———. 2019. “A mathematical theory of semantic development in deep neural networks.” *Proceedings of the National Academy of Sciences*. <https://arxiv.org/abs/1810.10531>.

Schulman, John, and Thinking Machines Lab. 2025. “LoRA Without Regret.” Thinking Machines Lab blog post, <https://thinkingmachines.ai/blog/lora/>.

Shah, Harshay, Kaustav Tamuly, Aditi Raghunathan, Prateek Jain, and Praneeth Netrapalli. 2020. “The Pitfalls of Simplicity Bias in Neural Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2006.07710>.

Shah, Rohin, Alex Irpan, Alexander Matt Turner, Anna Wang, Arthur Conmy, David Lindner, Jonah Brown-Cohen, et al. 2025. “An Approach to Technical AGI Safety and Security.” *arXiv Preprint arXiv:2504.01849*. <https://arxiv.org/abs/2504.01849>.

Shah, Rohin, Vikrant Varma, Ramana Kumar, Mary Phuong, Victoria Krakovna, Jonathan Uesato, and Zac Kenton. 2022. “Goal Misgeneralization: Why Correct Specifications Aren’t Enough For Correct Goals.” *arXiv Preprint arXiv:2210.01790*. <https://arxiv.org/abs/2210.01790>.

Shahverdi, Vahid, Giovanni Luca Marchetti, and Kathlén Kohn. 2025. “On the Geometry and Optimization of Polynomial Convolutional Networks.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2410.00722>.

———. 2026. “Learning on a Razor’s Edge: Identifiability and Singularity of Polynomial Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2505.11846>.

Shao, Rulin, Shuyue Stella Li, Rui Xin, Scott Geng, Yiping Wang, Sewoong Oh, Simon Shaolei Du, et al. 2025. “Spurious Rewards: Rethinking Training Signals in RLVR.” *arXiv Preprint arXiv:2506.10947*. <https://arxiv.org/abs/2506.10947>.

Shao, Zhihong, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, et al. 2024. “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.” *arXiv Preprint arXiv:2402.03300*. <https://arxiv.org/abs/2402.03300>.

Sharkey, Lee, Bilal Chughtai, Joshua Batson, Jack Lindsey, Jeff Wu, Lucius Bushnaq, Nicholas Goldowsky-Dill, et al. 2025. “Open Problems in Mechanistic Interpretability.” *arXiv Preprint arXiv:2501.16496*. <https://arxiv.org/abs/2501.16496>.

Sharma, Mrinank, Meg Tong, Tomasz Korbak, David Duvenaud, Amanda Askell, Samuel R. Bowman, Newton Cheng, et al. 2024. “Towards Understanding Sycophancy in Language Models.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2310.13548>.

Sheen, Heejune, Siyu Chen, Tianhao Wang, and Harrison H. Zhou. 2024. “Implicit Regularization of Gradient Flow on One-Layer Softmax Attention.” *arXiv Preprint arXiv:2403.08699*. <https://arxiv.org/abs/2403.08699>.

Shenfeld, Idan, Jyothish Pari, and Pulkit Agrawal. 2026. “RL’s Razor: Why Online Reinforcement Learning Forgets Less.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2509.04259>.

Sheshadri, Abhay, John Hughes, Julian Michael, Alex Mallen, Arun Jose, Janus, and Fabien Roger. 2025. “Why Do Some Language Models Fake Alignment While Others Don’t?” *arXiv Preprint arXiv:2506.18032*. <https://arxiv.org/abs/2506.18032>.

Shi, Dan, Zhuowen Han, Simon Ostermann, Renren Jin, Josef van Genabith, and Deyi Xiong. 2026. “Why Does Reinforcement Learning Generalize? A Feature-Level Mechanistic Study of Post-Training in Large Language Models.” In *Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)*. <https://arxiv.org/abs/2604.25011>.

Shin, Baekrok, and Chulhee Yun. 2026. “Implicit Bias and Loss of Plasticity in Matrix Completion: Depth Promotes Low-Rankness.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2603.04703>.

Singh, Aaditya K., Stephanie C. Y. Chan, Ted Moskovitz, Erin Grant, Andrew M. Saxe, and Felix Hill. 2023. “The Transient Nature of Emergent In-Context Learning in Transformers.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2311.08360>.

Singh, Aaditya K., Ted Moskovitz, Felix Hill, Stephanie C. Y. Chan, and Andrew M. Saxe. 2024. “What needs to go right for an induction head? A mechanistic study of in-context learning circuits and their formation.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2404.07129>.

Singhal, Prasann, Tanya Goyal, Jiacheng Xu, and Greg Durrett. 2024. “A Long Way to Go: Investigating Length Correlations in RLHF.” In *Conference on Language Modeling (COLM)*. <https://arxiv.org/abs/2310.03716>.

Skalse, Joar, Nikolaus H. R. Howe, Dmitrii Krasheninnikov, and David Krueger. 2022. “Defining and Characterizing Reward Hacking.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2209.13085>.

Smith, Samuel L., Benoit Dherin, David G. T. Barrett, and Soham De. 2021. “On the Origin of Implicit Regularization in Stochastic Gradient Descent.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2101.12176>.

Soligo, Anna, Edward Turner, Senthooran Rajamanoharan, and Neel Nanda. 2025. “Convergent Linear Representations of Emergent Misalignment.” *arXiv Preprint arXiv:2506.11618*. <https://arxiv.org/abs/2506.11618>.

———. 2026. “Emergent Misalignment is Easy, Narrow Misalignment is Hard.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2602.07852>.

Soltanolkotabi, Mahdi, Adel Javanmard, and Jason D. Lee. 2019. “Theoretical insights into the optimization landscape of over-parameterized shallow neural networks.” *IEEE Transactions on Information Theory*. <https://arxiv.org/abs/1707.04926>.

Soltanolkotabi, Mahdi, Dominik Stöger, and Changzhi Xie. 2023. “Implicit Balancing and Regularization: Generalization and Convergence Guarantees for Overparameterized Asymmetric Matrix Sensing.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2303.14244>.

Somerstep, Seamus, Felipe Maia Polo, Moulinath Banerjee, Ya’acov Ritov, Mikhail Yurochkin, and Yuekai Sun. 2025. “A transfer learning framework for weak-to-strong generalization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2405.16236>.

Soudry, Daniel, Elad Hoffer, Mor Shpigel Nacson, Suriya Gunasekar, and Nathan Srebro. 2018. “The Implicit Bias of Gradient Descent on Separable Data.” *Journal of Machine Learning Research* 19 (70): 1–57. <https://arxiv.org/abs/1710.10345>.

Stöger, Dominik, and Mahdi Soltanolkotabi. 2021. “Small random initialization is akin to spectral learning: Optimization and generalization guarantees for overparameterized low-rank matrix reconstruction.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2106.15013>.

Stoudenmire, E. Miles, and David J. Schwab. 2016. “Supervised Learning with Quantum-Inspired Tensor Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1605.05775>.

Súkeník, Peter, Marco Mondelli, and Christoph Lampert. 2024. “Neural Collapse versus Low-rank Bias: Is Deep Neural Collapse Really Optimal?” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.14468>.

Sun, Haoyuan, Kwangjun Ahn, Christos Thrampoulidis, and Navid Azizan. 2022. “Mirror Descent Maximizes Generalized Margin and Can Be Implemented Efficiently.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2205.12808>.

Tajwar, Fahim, Anikait Singh, Archit Sharma, Rafael Rafailov, Jeff Schneider, Tengyang Xie, Stefano Ermon, Chelsea Finn, and Aviral Kumar. 2024. “Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2404.14367>.

Tan, Daniel, Anders Woodruff, Niels Warncke, Arun Jose, Maxime Riché, David Demitri Africa, and Mia Taylor. 2025. “Inoculation Prompting: Eliciting traits from LLMs during training can suppress them at test-time.” *arXiv Preprint arXiv:2510.04340*. <https://arxiv.org/abs/2510.04340>.

Tang, Yunhao, Zhaohan Daniel Guo, Pierre Harvey Richemond, Bernardo Ávila Pires, Yash Chandak, Rémi Munos, Mark Rowland, et al. 2023. “Understanding Self-Predictive Learning for Reinforcement Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2212.03319>.

Tang, Yunhao, and Rémi Munos. 2023. “Towards a Better Understanding of Representation Dynamics under TD-learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2305.18491>.

Templeton, Adly et al. 2024. “Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet.” Transformer Circuits Thread. <https://arxiv.org/abs/2605.29358>.

Thrampoulidis, Christos. 2024. “Implicit Optimization Bias of Next-Token Prediction in Linear Models.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2402.18551>.

Tian, Yuandong, Yiping Wang, Beidi Chen, and Simon Du. 2023. “Scan and Snap: Understanding Training Dynamics and Token Composition in 1-layer Transformer.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2305.16380>.

Timor, Nadav, Gal Vardi, and Ohad Shamir. 2023. “Implicit Regularization Towards Rank Minimization in ReLU Networks.” In *Proceedings of the International Conference on Algorithmic Learning Theory (ALT)*. <https://arxiv.org/abs/2201.12760>.

Trager, Matthew, Kathlén Kohn, and Joan Bruna. 2020. “Pure and Spurious Critical Points: a Geometric Study of Linear Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1910.01671>.

Treutlein, Johannes, Dami Choi, Jan Betley, Samuel Marks, Cem Anil, Roger Grosse, and Owain Evans. 2024. “Connecting the Dots: LLMs can Infer and Verbalize Latent Structure from Disparate Training Data.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2406.14546>.

Tsilivis, Nikolaos, Eitan Gronich, Julia Kempe, and Gal Vardi. 2025. “Flavors of Margin: Implicit Bias of Steepest Descent in Homogeneous Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2410.22069>.

Tu, Zhenfeng, Santiago Aranguri, and Arthur Jacot. 2024. “Mixed Dynamics In Linear Networks: Unifying the Lazy and Active Regimes.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.17580>.

Turner, Edward, Anna Soligo, Mia Taylor, Senthooran Rajamanoharan, and Neel Nanda. 2025. “Model Organisms for Emergent Misalignment.” *arXiv Preprint arXiv:2506.11613*. <https://arxiv.org/abs/2506.11613>.

Usevich, Konstantin, Ricardo Borsoi, Clara Dérand, and Marianne Clausel. 2025. “Identifiability of Deep Polynomial Neural Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2506.17093>.

Valle-Pérez, Guillermo, Chico Q. Camargo, and Ard A. Louis. 2019. “Deep learning generalizes because the parameter-function map is biased towards simple functions.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1805.08522>.

Vardi, Gal. 2023. “On the Implicit Bias in Deep-Learning Algorithms.” *Communications of the ACM* 66 (6): 86–93. <https://arxiv.org/abs/2208.12591>.

Vardi, Gal, and Ohad Shamir. 2021. “Implicit Regularization in ReLU Networks with the Square Loss.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2012.05156>.

Vardi, Gal, Ohad Shamir, and Nathan Srebro. 2022. “On Margin Maximization in Linear and ReLU Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2110.02732>.

Vardi, Gal, Gilad Yehudai, and Ohad Shamir. 2022. “Gradient Methods Provably Converge to Non-Robust Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2202.04347>.

Varma, Vikrant, Rohin Shah, Zachary Kenton, János Kramár, and Ramana Kumar. 2023. “Explaining grokking through circuit efficiency.” *arXiv Preprint arXiv:2309.02390*. <https://arxiv.org/abs/2309.02390>.

Vaškevičius, Tomas, Varun Kanade, and Patrick Rebeschini. 2019. “Implicit Regularization for Optimal Sparse Recovery.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1909.05122>.

Vasudeva, Bhavya, Puneesh Deora, and Christos Thrampoulidis. 2025. “Implicit Bias and Fast Convergence Rates for Self-attention.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2402.05738>.

Vasudeva, Bhavya, Deqing Fu, Tianyi Zhou, Elliott Kau, Youqi Huang, and Vatsal Sharan. 2025. “Transformers Learn Low Sensitivity Functions: Investigations and Implications.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2403.06925>.

Vojnovic, Milan, and Se-Young Yun. 2025. “What is the Alignment Objective of GRPO?” *arXiv Preprint arXiv:2502.18548*. <https://arxiv.org/abs/2502.18548>.

von Oswald, Johannes, Eyvind Niklasson, Ettore Randazzo, João Sacramento, Alexander Mordvintsev, Andrey Zhmoginov, and Max Vladymyrov. 2023. “Transformers learn in-context by gradient descent.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2212.07677>.

Wang, Bohan, Qi Meng, Wei Chen, and Tie-Yan Liu. 2021. “The Implicit Bias for Adaptive Optimization Algorithms on Homogeneous Neural Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2012.06244>.

Wang, George, Jesse Hoogland, Stan van Wingerden, Zach Furman, and Daniel Murfet. 2025. “Differentiation and Specialization of Attention Heads via the Refined Local Learning Coefficient.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2410.02984>.

Wang, George, and Daniel Murfet. 2026. “Patterning: The Dual of Interpretability.” *arXiv Preprint arXiv:2601.13548*. <https://arxiv.org/abs/2601.13548>.

Wang, Miles, Tom Dupré la Tour, Olivia Watkins, Alex Makelov, Ryan A. Chi, Samuel Miserendino, Jeffrey Wang, et al. 2026. “Persona Features Control Emergent Misalignment.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2506.19823>.

Wang, Shenzhi, Le Yu, Chang Gao, Chujie Zheng, Shixuan Liu, Rui Lu, Kai Dang, et al. 2025. “Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2506.01939>.

Wang, Xiang, Chenwei Wu, Jason D. Lee, Tengyu Ma, and Rong Ge. 2020. “Beyond Lazy Training for Over-parameterized Tensor Decomposition.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2010.11356>.

Wang, Yiping, Qing Yang, Zhiyuan Zeng, Liliang Ren, Liyuan Liu, Baolin Peng, Hao Cheng, et al. 2025. “Reinforcement Learning for Reasoning in Large Language Models with One Training Example.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2504.20571>.

Wang, Zihan, and Arthur Jacot. 2024. “Implicit bias of SGD in $L_{2}$-regularized linear DNNs: One-way jumps from high to low rank.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2305.16038>.

Wanner, Miriam, Hannah Collison, William Jurayj, Benjamin Van Durme, Mark Dredze, and William Walden. 2026. “Weird Generalization is Weirdly Brittle.” *arXiv Preprint arXiv:2604.10022*. <https://arxiv.org/abs/2604.10022>.

Watanabe, Sumio. 2009. *Algebraic Geometry and Statistical Learning Theory*. Cambridge University Press.

Wen, Jiaxin, Ruiqi Zhong, Akbir Khan, Ethan Perez, Jacob Steinhardt, Minlie Huang, Samuel R. Bowman, He He, and Shi Feng. 2025. “Language Models Learn to Mislead Humans via RLHF.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2409.12822>.

Wentworth, John. 2021. “Testing the Natural Abstraction Hypothesis: Project Intro.” LessWrong / AI Alignment Forum post.

Wichers, Nevan, Aram Ebtekar, Ariana Azarbal, Victor Gillioz, Christine Ye, Emil Ryd, Neil Rathi, et al. 2025. “Inoculation Prompting: Instructing LLMs to misbehave at train-time improves test-time alignment.” *arXiv Preprint arXiv:2510.05024*. <https://arxiv.org/abs/2510.05024>.

Williams, Francis, Matthew Trager, Claudio Silva, Daniele Panozzo, Denis Zorin, and Joan Bruna. 2019. “Gradient Dynamics of Shallow Univariate ReLU Networks.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/1906.07842>.

Wilson, Andrew Gordon. 2025. “Deep Learning is Not So Mysterious or Different.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2503.02113>.

Woodworth, Blake, Suriya Gunasekar, Jason D. Lee, Edward Moroshko, Pedro Savarese, Itay Golan, Daniel Soudry, and Nathan Srebro. 2020. “Kernel and Rich Regimes in Overparametrized Models.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2002.09277>.

Wu, Fang, Weihao Xuan, Danny Xing, Ximing Lu, Mingjie Liu, Yi Dong, Zaid Harchaoui, and Yejin Choi. 2025. “The Invisible Leash: Why RLVR May or May Not Escape Its Origin.” *arXiv Preprint arXiv:2507.14843*. <https://arxiv.org/abs/2507.14843>.

Wu, Jingfeng, Peter L. Bartlett, Matus Telgarsky, and Bin Yu. 2024. “Large Stepsize Gradient Descent for Logistic Loss: Non-Monotonicity of the Loss Improves Optimization Efficiency.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2402.15926>.

Wu, Jingfeng, Vladimir Braverman, and Jason D. Lee. 2023. “Implicit Bias of Gradient Descent for Logistic Regression at the Edge of Stability.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2305.11788>.

Wu, Robert, and Vardan Papyan. 2024. “Linguistic Collapse: Neural Collapse in (Large) Language Models.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.17767>.

Wu, Yongtao, Mahdi Mansouri, and Zhenyu Zhu. 2026. “From Spectral to Frobenius: When Muon Loses Its Spectral Implicit Bias.” *arXiv Preprint arXiv:2610.20112*. <https://arxiv.org/abs/2610.20112>.

Wu, Yongtao, Zhenyu Zhu, Fanghui Liu, Grigorios G Chrysos, and Volkan Cevher. 2022. “Extrapolation and Spectral Bias of Neural Nets with Hadamard Product: a Polynomial Net Study.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2209.07736>.

Wurgaft, Daniel, Ekdeep Singh Lubana, Core Francisco Park, Hidenori Tanaka, Gautam Reddy, and Noah D. Goodman. 2025. “In-Context Learning Strategies Emerge Rationally.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2506.17859>.

Xiao, Chenjun, Bo Dai, Jincheng Mei, Oscar A. Ramirez, Ramki Gummadi, Chris Harris, and Dale Schuurmans. 2022. “Understanding and Leveraging Overparameterization in Recursive Value Estimation.” In *International Conference on Learning Representations (ICLR)*.

Xiao, Jiancong, Ziniu Li, Xingyu Xie, Emily Getzen, Cong Fang, Qi Long, and Weijie J. Su. 2025. “On the Algorithmic Bias of Aligning Large Language Models with RLHF: Preference Collapse and Matching Regularization.” *Journal of the American Statistical Association* 120: 2154–64. <https://doi.org/10.1080/01621459.2025.2555067>.

Xie, Shuo, and Zhiyuan Li. 2024. “Implicit Bias of AdamW: $\ell_\infty$ Norm Constrained Optimization.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2404.04454>.

Xu, Zhi-Qin John, Yaoyu Zhang, Tao Luo, Yanyang Xiao, and Zheng Ma. 2020. “Frequency Principle: Fourier Analysis Sheds Light on Deep Neural Networks.” *Communications in Computational Physics* 28 (5): 1746–67. <https://arxiv.org/abs/1901.06523>.

Yang, Ge, Anurag Ajay, and Pulkit Agrawal. 2022. “Overcoming the Spectral Bias of Neural Value Approximation.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2206.04672>.

Yang, Greg, and Edward J. Hu. 2021. “Feature Learning in Infinite-Width Neural Networks.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2011.14522>.

Yang, Zhilin, Zihang Dai, Ruslan Salakhutdinov, and William W. Cohen. 2018. “Breaking the Softmax Bottleneck: A High-Rank RNN Language Model.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1711.03953>.

Yue, Yang, Zhiqi Chen, Rui Lu, Andrew Zhao, Zhaokai Wang, Yang Yue, Shiji Song, and Gao Huang. 2025. “Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2504.13837>.

Yun, Chulhee, Shankar Krishnan, and Hossein Mobahi. 2021. “A Unifying View on Implicit Bias in Training Linear Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2010.02501>.

Zhang, Chenyang, Difan Zou, and Yuan Cao. 2024. “The Implicit Bias of Adam on Separable Data.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2406.10650>.

Zhang, Chiyuan, Samy Bengio, Moritz Hardt, Benjamin Recht, and Oriol Vinyals. 2017. “Understanding deep learning requires rethinking generalization.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1611.03530>.

Zhang, Ruiqi, Spencer Frei, and Peter L. Bartlett. 2024. “Trained Transformers Learn Linear Models In-Context.” *Journal of Machine Learning Research* 25 (49): 1–55. <https://arxiv.org/abs/2306.09927>.

Zhang, Shi-Xin, and Yu-Qin Chen. 2026. “Quantum Subliminal Learning.” *arXiv Preprint arXiv:2605.29557*. <https://arxiv.org/abs/2605.29557>.

Zhao, Yize, Tina Behnia, Vala Vakilian, and Christos Thrampoulidis. 2024. “Implicit Geometry of Next-token Prediction: From Language Sparsity Patterns to Model Representations.” In *Conference on Language Modeling (COLM)*. <https://arxiv.org/abs/2408.15417>.

Zhao, Yize, and Christos Thrampoulidis. 2025. “Geometry of Semantics in Next-Token Prediction: How Optimization Implicitly Organizes Linguistic Representations.” *arXiv Preprint arXiv:2505.08348*. <https://arxiv.org/abs/2505.08348>.

Zhu, Hanlin, Baihe Huang, Shaolun Zhang, Michael Jordan, Jiantao Jiao, Yuandong Tian, and Stuart Russell. 2024. “Towards a Theoretical Understanding of the ’Reversal Curse’ via Training Dynamics.” In *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2405.04669>.

Zhu, Hanqing, Zhenyu Zhang, Hanxian Huang, DiJia Su, Zechun Liu, Jiawei Zhao, Igor Fedorov, et al. 2025. “The Path Not Taken: RLVR Provably Learns Off the Principals.” *arXiv Preprint arXiv:2511.08567*. <https://arxiv.org/abs/2511.08567>.

Zhu, Zhenyu, Fabian Latorre, Grigorios G Chrysos, and Volkan Cevher. 2022. “Controlling the Complexity and Lipschitz Constant improves polynomial nets.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2202.05068>.

Ziyin, Liu. 2024. “Symmetry Induces Structure and Constraint of Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2309.16932>.

# Appendix

## Appendix A. Conventions, notation and sources

**Notation.** $X\in\mathbb{R}^{n\times d}$ is the data matrix with labels $y$; $L$ is the empirical loss; $\eta$ is the step size; GF is gradient flow and GD gradient descent. “Exponentially tailed” losses include logistic and exponential loss. $\|\cdot\|_*$ is the nuclear norm and $\|\cdot\|_{\mathrm{op}}$ the spectral norm. For a deep linear network (DLN), $W_e=W_N\cdots W_1$ is the end-to-end matrix. A network is $L$-homogeneous if $f(c\theta;x)=c^Lf(\theta;x)$ for $c\gt 0$.

**Rigor labels.** As in the main text: [P] proven in a stated model; [C] conjecture; [E] controlled experiment; [O] observational; [A] conceptual argument; [prelim.] 2025–2026 preprint. Formal statements are paraphrased in our notation; the formulas they quote were checked against the cited papers in the citation audit that accompanies this review, but hypotheses are abbreviated, so the original should be consulted before quotation.

**Bibliography.** Titles, full author lists and identifiers of all entries with arXiv identifiers were checked against the arXiv API, and venues and years against Semantic Scholar, preferring the published version where one exists. This corrected several author lists in the notes (for example, (Alexander et al. 2023) and (Tsilivis et al. 2025)), and one candidate source (a 2025 preprint on sparse RL subnetworks) was excluded because it has been withdrawn. Blog posts, forum posts and reports without an arXiv version are cited as such.

**Origins.** The modern framing goes back to Neyshabur, Tomioka, and Srebro (2015); Neyshabur et al. (2017), who argued that the optimizer, not network size, provides the operative capacity control, and to Chiyuan Zhang et al. (2017), who showed that networks fit random labels. Vardi (2023) is a short survey.

## Appendix B. Linear models, optimizer geometry, and step-size and noise biases

**Theorem B.1** (Regression: GD and mirror descent). Let $Xw=y$ be underdetermined and consistent. GD on $\frac12\|Xw-y\|^2$ from $w_0$ with $\eta\lt 2/\|X\|_{\mathrm{op}}^2$ converges to $\mathop{\mathrm{arg\,min}}\lbrace \|w-w_0\|_2:Xw=y\rbrace $. Mirror descent with a strictly convex potential $\psi$ converges, when it converges to an interpolant, to $\mathop{\mathrm{arg\,min}}\lbrace D_\psi(w,w_0):Xw=y\rbrace $, and the same holds for stochastic mirror descent in the interpolating regime. [P] (Gunasekar et al. 2018a; Azizan and Hassibi 2019)

The GD part follows because iterates stay in $w_0+\mathrm{row}(X)$. The result depends on the potential and not on step size or momentum, which was the motivating question of Gunasekar et al. (2018a). For steepest descent with respect to a general norm, the regression limit depends on the step size, and even for infinitesimal steps it is not the norm’s minimum-distance interpolant (Gunasekar et al. 2018a).

**Theorem B.2** (Separable logistic regression). Let the data be linearly separable and let $\ell$ be smooth, decreasing and exponentially tailed. GD with a small enough constant step size satisfies $\|w_t\|\to\infty$ and

$$
\frac{w_t}{\|w_t\|}\to\frac{\hat w}{\|\hat w\|},\qquad \hat w=\mathop{\mathrm{arg\,min}}\lbrace \|w\|_2: y_ix_i^\top w\ge1\ \forall i\rbrace ,
$$

with $\|w_t\|\sim\log t$, directional error $O(1/\log t)$ and loss $O(1/t)$. [P] (Soudry et al. 2018)

Extensions: SGD with a fixed step size has the same limit (Nacson, Srebro, and Soudry 2019); normalized or aggressive step sizes speed up margin convergence (Nacson et al. 2019), a primal–dual analysis gives $O(1/t)$ margin and bias rates with an aggressive step-size schedule (Ji and Telgarsky 2021), and a momentum method derived from dual acceleration gives $\tilde O(1/t^2)$ margin rates (Ji, Srebro, and Telgarsky 2021). For non-separable data, GD converges in direction to the max-margin solution on the maximal separable subspace, plus a convergent component on its complement (Ji and Telgarsky 2019b). For general exponentially tailed losses, GD follows the regularization path (Ji et al. 2020). GD with *any* constant step size still converges in direction to the max-margin solution, and large steps with an initial unstable phase can accelerate optimization (J. Wu, Braverman, and Lee 2023; J. Wu et al. 2024) [P].

**Theorem B.3** (Steepest descent and mirror descent on separable data). For normalized steepest descent with respect to a norm $\|\cdot\|$ (infinitesimal step) on separable data with exponential loss, the margin converges to the $\|\cdot\|$-max-margin value, $\min_iy_ix_i^\top w_t/\|w_t\|\to\max_{\|w\|\le1}\min_iy_ix_i^\top w$. [P] (Gunasekar et al. 2018a). $p$-norm mirror descent maximizes the $\ell_p$ margin (Sun et al. 2022), and mirror flow with a general potential converges in direction to a max-margin solution for a norm determined by the potential’s behavior at infinity (Pesme, Dragomir, and Flammarion 2024) [P].

**Adaptive and geometry-aware optimizers.** Table 2 collects the optimizer-dependent margins. The unifying observation is that Adam without momentum or $\epsilon$ is sign descent, i.e. normalized steepest descent in $\ell_\infty$, and Shampoo or Muon is steepest descent in the spectral norm (Bernstein and Newhouse 2024). AdaGrad’s limit direction depends on the limiting preconditioner and hence on the trajectory (Qian and Qian 2019). With a fixed $\epsilon\gt 0$, the exponential-moving-average conditioners of RMSProp and Adam let them maximize the $\ell_2$ margin on homogeneous networks (limit directions are KKT points), whereas AdaGrad’s accumulated conditioner does not (B. Wang et al. 2021).

| Optimizer                           | Selected solution (separable, exp. tail)                                 | Status  | References                                                |
|:------------------------------------|:-------------------------------------------------------------------------|:--------|:----------------------------------------------------------|
| GD, SGD                             | $\ell_2$ max margin                                                      | P       | Soudry et al. (2018); Nacson, Srebro, and Soudry (2019)   |
| Mirror descent ($\ell_p$)           | $\ell_p$ max margin                                                      | P       | Sun et al. (2022); Pesme, Dragomir, and Flammarion (2024) |
| Sign-GD, Adam ($\epsilon\to0$)      | $\ell_\infty$ max margin                                                 | P       | Chenyang Zhang, Zou, and Cao (2024)                       |
| AdamW (decay $\lambda$)             | KKT of $\min L$ s.t. $\Vert w\Vert _\infty\le1/\lambda$ (if $\beta_1\le\beta_2$) | P       | Xie and Li (2024)                                         |
| Spectral descent, Muon              | spectral-norm max margin (multiclass)                                    | P       | Fan, Schmidt, and Thrampoulidis (2025)                    |
| Steepest descent, homogeneous nets  | KKT of the $\Vert \cdot\Vert $-margin problem                                    | P       | Tsilivis et al. (2025)                                    |
| Adam, Muon, smooth homogeneous nets | optimizer-specific margin KKT points                                     | P       | Gronich and Vardi (2026a)                                 |
| Per-sample (incremental) Adam       | departs from $\ell_\infty$; data-dependent                               | P       | Baek, Song, and Yun (2026)                                |
| Adam with LR schedule               | margin bias depends on schedule                                          | prelim. | Gronich and Vardi (2026b)                                 |
| Muon, finite Newton–Schulz          | Frobenius rather than spectral margin                                    | prelim. | Y. Wu, Mansouri, and Zhu (2026)                           |

*Table 2.* Optimizer-dependent implicit bias on separable data.

**Step size and noise.** Backward-error analysis shows that GD with step $\eta$ follows, to leading order, the gradient flow of $\tilde L=L+\frac{\eta}{4}\|\nabla L\|^2$ (*implicit gradient regularization*) (Barrett and Dherin 2021). For SGD with batch size $B$ the modified loss adds $\frac{\eta}{4m}\sum_k\|\nabla\hat L_k\|^2$ over the $m$ mini-batches of an epoch, for the mean iterate under random shuffling (Smith et al. 2021) (both statements to leading order in $\eta$). Label-noise SGD near a manifold $\Gamma$ of global minimizers is a local Ornstein–Uhlenbeck process that drifts to reduce a flatness regularizer (Blanc et al. 2020). Globally it converges to stationary points of $\operatorname{tr}\nabla^2L$ restricted to the zero-loss set (Damian, Ma, and Lee 2021), and Z. Li, Wang, and Arora (2022) derive the limiting SDE on $\Gamma$, whose drift is a projected gradient of $\operatorname{tr}\nabla^2L$ for label noise [P]. GD on neural networks typically trains at the *edge of stability* (EoS), where $\lambda_{\max}(\nabla^2L)$ hovers near $2/\eta$ (J. M. Cohen et al. 2021) [E]. Under assumptions, the dynamics self-stabilize and track projected GD on $\lbrace \lambda_{\max}\le2/\eta\rbrace $ (Damian, Nichani, and Lee 2023), and normalized losses produce a sharpness-reduction flow (Arora, Li, and Panigrahi 2022) [P]. Adaptive methods stabilize the *preconditioned* sharpness instead (J. M. Cohen et al. 2022) [E], and large-step SGD learns sparse features (Andriushchenko et al. 2023) [E]. Linear stability bounds the curvature of minima reachable with step $\eta$; for ReLU networks this becomes a function-space bound (App. F) (Mulayoff, Michaeli, and Soudry 2021; Nacson et al. 2023).

**Remark B.4** (Asymptotics versus practice). Margin convergence at rate $O(1/\log t)$ means that asymptotic statements may say little at practical training lengths. In diagonal models, reaching the rich-regime margin can require exponentially small loss, and there is a trade-off between initialization scale and training accuracy (Moroshko et al. 2020) [P].

## Appendix C. Diagonal networks, matrix factorization and deep linear networks

### C.1 Diagonal linear networks

**Theorem C.1** (Initialization scale interpolates $\ell_1$ and $\ell_2$). Consider regression with $\beta=u\odot u-v\odot v$ (depth 2) and $u(0)=v(0)=\alpha\mathbf 1$. If gradient flow converges to an interpolant $\beta_\infty^\alpha$, then

$$
\beta_\infty^\alpha=\mathop{\mathrm{arg\,min}}\lbrace Q_\alpha(\beta): X\beta=y\rbrace ,\quad Q_\alpha(\beta)=\alpha^2\sum_iq(\beta_i/\alpha^2),\quad q(z)=2-\sqrt{4+z^2}+z\,\mathrm{arcsinh}(z/2).
$$

As $\alpha\to0$, $\beta^\alpha_\infty$ tends to the minimum-$\ell_1$ interpolant; as $\alpha\to\infty$, to the minimum-$\ell_2$ interpolant. For depth $D\gt 2$ an analogous potential holds, and the $\ell_1$ limit is approached at polynomially rather than exponentially small $\alpha$. [P] (Woodworth et al. 2020)

Gradient flow on this parameterization is mirror flow with a hyperbolic-entropy potential, which explains the result. With unequal initial scales on $u$ and $v$ (the *shape*), the potential changes, and an unbalanced shape can push back toward $\ell_2$ (Azulay et al. 2021). General commuting reparameterizations are equivalent to mirror descent (Z. Li et al. 2022) [P]. *Effective initialization:* SGD reaches the solution of the same problem with a smaller effective scale $\alpha_\infty\lt \alpha$, shrunk roughly uniformly across coordinates, which helps sparse recovery (Pesme, Pillaud-Vivien, and Flammarion 2021). Large-step GD shrinks non-uniformly and can hurt, while large-step SGD helps; at EoS the effective scale is set by the stability dynamics (Even et al. 2023) [P]. The step size alone can change the bias qualitatively (Nacson et al. 2022). The shape of the noise covariance also matters: in a quadratically parameterized linear model, SGD with label noise recovers the sparse ground truth from arbitrary initialization, whereas SGD with Gaussian noise, or GD, overfits to dense solutions with large norm (HaoChen et al. 2021) [P]. *Incremental learning:* as $\alpha\to0$, coordinates activate one at a time and the trajectory visits saddles that solve constrained $\ell_1$ problems (Gissin, Shalev-Shwartz, and Daniely 2020; Berthier 2023; Pesme and Flammarion 2023) [P]. *Statistics:* early-stopped GD on the Hadamard parameterization achieves minimax-optimal sparse recovery (Vaškevičius, Kanade, and Rebeschini 2019), and deeper Hadamard parameterizations promote sparsity more strongly (Chou, Maly, and Rauhut 2023) [P]. A 2026 preprint relates (S)GD on deep diagonal networks to weighted $\ell_1$ minimization (Bartolomaeus and Rauhut 2026) [prelim.].

### C.2 Matrix sensing and matrix factorization

**Conjecture C.2** (Nuclear-norm conjecture). For symmetric matrix sensing with $\mathcal A(W)=y$ and $W=UU^\top$, $U\in\mathbb{R}^{d\times d}$, gradient flow from $U(0)=\alpha I$ converges, as $\alpha\to0$, to $\mathop{\mathrm{arg\,min}}\lbrace \|W\|_*:\mathcal A(W)=y, W\succeq0\rbrace $. (Gunasekar et al. 2017)

Gunasekar et al. (2017) proved this for commuting measurement matrices. Arora, Cohen, Hu, et al. (2019) extended it to depth $N$ (still commuting) and showed empirically that depth sharpens the low-rank tendency beyond any nuclear-norm explanation. Razin and Cohen (2020) constructed matrix-completion problems on which gradient flow drives *all norms and quasi-norms* to infinity while the effective rank decreases [P]. They proposed rank, not a norm, as the right description. Z. Li, Luo, and Lyu (2021) proved that depth-2 factorization with infinitesimal initialization is equivalent to *Greedy Low-Rank Learning*: it learns the best rank-1 solution, escapes along the top eigenvector, and so on [P]. Under RIP, small initialization gives exact low-rank recovery with an over-parameterized factor (Yuanzhi Li, Ma, and Zhang 2018), and small random initialization behaves like spectral initialization followed by local refinement (Stöger and Soltanolkotabi 2021). Asymmetric factorizations balance themselves implicitly (Soltanolkotabi, Stöger, and Xie 2023) [P]. Deep factorization dynamics show an implicit bias toward low effective rank (Chou et al. 2024), and a fine-grained analysis characterizes incremental learning in matrix sensing (Jin et al. 2023) [P]. A 2026 paper connects the depth-induced low-rank bias to loss of plasticity when targets change (Shin and Yun 2026).

**Proposition C.3** (Singular-value dynamics of deep factorization). Let $W_e=W_N\cdots W_1$ be trained by gradient flow on $\ell(W_e)$ from a balanced initialization, with $W_e=\sum_r\sigma_ru_rv_r^\top$ an analytic SVD. Then $\dot\sigma_r=-N(\sigma_r^2)^{1-1/N}\langle\nabla\ell(W_e),u_rv_r^\top\rangle$. [P] (Arora, Cohen, Hu, et al. 2019)

For $N\ge2$ the factor $\sigma_r^{2-2/N}$ makes small singular values move slowly and large ones fast (“rich get richer”), the mechanism behind the low-rank bias. The same exponent, with tensor order or multilinearity degree in place of depth, appears for tensor factorizations (App. E).

### C.3 Deep linear networks

**Theorem C.4** (Conservation laws and end-to-end dynamics). Under gradient flow on $L(W_N\cdots W_1)$, the matrices $D_j=W_{j+1}^\top W_{j+1}-W_jW_j^\top$ are constant in time (Du, Hu, and Lee 2018; Arora, Cohen, and Hazan 2018), and for a number of ReLU architectures the known laws are all the independent conservation laws (Marcotte, Gribonval, and Peyré 2023). If $D_j=0$ for all $j$ (balanced initialization), then

$$
\dot W_e=-\sum_{j=1}^N\big(W_eW_e^\top\big)^{\frac{j-1}{N}}\nabla L(W_e)\big(W_e^\top W_e\big)^{\frac{N-j}{N}},
$$

which for $N\ge2$ is not the gradient flow of any function of $W_e$. [P] (Arora, Cohen, and Hazan 2018)

Momentum flows have time-dependent conservation laws (Marcotte, Gribonval, and Peyré 2024), and conservation laws extend to ResNets and transformers (Marcotte, Gribonval, and Peyré 2025) [P]. Weight decay, finite steps and stochasticity break symmetries, and the resulting broken laws govern the dynamics (Kunin et al. 2021); more generally, symmetries induce structure and constraints on learning (Ziyin 2024). Convergence to global minima is linear under approximately balanced initialization with a deficiency margin (Arora, Cohen, Golowich, et al. 2019); Riemannian-flow formulations give convergence to global minimizers (Bah et al. 2022); and the imbalance at initialization controls both convergence rate and implicit bias (Min et al. 2021) [P].

**Exact dynamics and incremental learning.** For whitened inputs and a teacher with singular values $s_\alpha$, two-layer linear networks from small, aligned initialization learn each mode on a sigmoidal trajectory. The mode with strength $s$ is learned at time of order $(\tau/s)\ln(s/a_0)$ for initial size $a_0$, producing stage-like learning (Saxe, McClelland, and Ganguli 2014). This was later used to model semantic development (Saxe, McClelland, and Ganguli 2019) [P]. Discrete GD also learns components sequentially (Gidel, Bach, and Lacoste-Julien 2019). For deep linear networks from vanishingly small generic initialization, Jacot et al. (2021) conjecture a saddle-to-saddle trajectory that visits saddles of increasing rank, and prove the dynamics between the first two saddles [C]. A 2026 preprint studies how SGD noise interacts with this regime (Corlouer et al. 2026) [prelim.].

**Lazy versus rich, exactly.** For $\lambda$-balanced initializations ($W_2^\top W_2-W_1W_1^\top=\lambda I$), exact solutions track representations and the NTK from the rich ($\lambda\approx0$) to the lazy ($|\lambda|\to\infty$) regime (Dominé et al. 2025). Unbalanced “upstream” initializations accelerate rich feature learning (Kunin et al. 2024), and mixed regimes interpolate between the two (Tu, Aranguri, and Jacot 2024) [P].

**Classification, convolution and noise.** On separable data with logistic loss, the layers of a DLN asymptotically align (each $W_j$ becomes rank one, with adjacent singular vectors matched), and $W_e$ converges in direction to the $\ell_2$ max-margin predictor (Ji and Telgarsky 2019a); directional convergence holds for general homogeneous networks (Ji and Telgarsky 2020) [P]. Depth-$L$ linear *convolutional* networks instead converge to a stationary point of an $\ell_{2/L}$ bridge penalty on the discrete Fourier transform of the predictor (Gunasekar et al. 2018b), a result unified with diagonal networks through a tensor formulation (Yun, Krishnan, and Mobahi 2021) [P]. With SGD and $L_2$ regularization, the dynamics jump from high to low rank but never back (Z. Wang and Jacot 2024). Gradient noise attracts the dynamics to invariant sets corresponding to simpler subnetworks (“stochastic collapse”) (F. Chen et al. 2023) [P]. Deeper (linear or linearizable) networks find embeddings of lower effective rank (Huh et al. 2023) [E].

## Appendix D. Deep polynomial networks

**Definition D.1** (Polynomial network, neuromanifold, neurovariety). A polynomial neural network (PNN) with widths $(d_0,\dots,d_L)$ and activation $\sigma_r(t)=t^r$ (applied coordinatewise) is $f_\theta(x)=W_L\sigma_r(W_{L-1}\cdots\sigma_r(W_1x))$. Its *neuromanifold* $\mathcal M=\lbrace f_\theta\rbrace $ is a semialgebraic subset of a space of polynomial maps, and its Zariski closure is the *neurovariety*. (Kileel, Trager, and Bruna 2019; Kubjas, Li, and Wiesmann 2024)

The dimension of the neurovariety, and the activation degree beyond which it reaches its expected dimension, are studied by Kileel, Trager, and Bruna (2019); Finkel et al. (2025). Generic identifiability of deep PNNs holds under width conditions (Usevich et al. 2025), and “lightning” (polynomial) self-attention has computable dimension and identifiability (Henry, Marchetti, and Kohn 2025). Marchetti et al. (2025) propose *neuroalgebraic geometry* as a program in which implicit-bias questions become questions about how GD interacts with the parameterization’s critical locus and the variety’s singular strata. Linear networks are the template: critical points of $L\circ\mu$ split into *pure* critical points (of $L$ on the function space) and *spurious* ones (where $d\mu$ drops rank), and lower-rank matrices are both the singular locus of the determinantal variety and critical points of the parameterization (Trager, Kohn, and Bruna 2020). For linear convolutional networks, optimized parameters often correspond to repeated filters, which are singular points of the function space (Kohn et al. 2022); when all strides exceed one, generic non-zero critical points are smooth interior points (Kohn et al. 2024) [P].

**Proposition D.2** (Homogeneity degree, elementary). If every weight matrix of a depth-$L$ PNN with activation $t^r$ is scaled by $c\gt 0$, the output is scaled by $c^{1+r+\dots+r^{L-1}}=c^{(r^L-1)/(r-1)}$. Hence PNNs are homogeneous, and the directional-convergence and KKT results for homogeneous networks (Theorem F.1) apply to classification with exponentially tailed losses.

**Quadratic networks.** A two-layer network with $\sigma(t)=t^2$ and unit outer weights computes $x^\top UU^\top x$, a PSD matrix factorization. With weight decay, the problem is equivalent to nuclear-norm minimization, and over-parameterization removes spurious local minima (Du and Lee 2018; Soltanolkotabi, Javanmard, and Lee 2019) [P]. From small initialization, GD finds low-rank solutions (few active neurons) under RIP-type conditions (Yuanzhi Li, Ma, and Zhang 2018) [P]. Statistical-physics and high-dimensional analyses give exact learning curves and the role of over-parameterization (Sarao Mannelli, Vanden-Eijnden, and Zdeborová 2020; Martin, Bach, and Biroli 2024), including a 2026 DMFT analysis of extensive-width quadratic networks with an exact recovery threshold (Martin, Biroli, and Bach 2026) [P]. Landscapes of shallow polynomial networks are classified through an Eckart–Young-type analysis, and bad minima and spurious valleys can persist even at large width (Arjevani et al. 2026) [P].

**The singularity bias.** Shahverdi, Marchetti, and Kohn (2026) study identifiability and singularities of the neuromanifolds of polynomial MLPs and CNNs: singularities arise from sparse subnetworks (completely characterized for CNNs, partially for MLPs), and for MLPs, but not for CNNs, they prove that these singularities often correspond to critical points of the mean-squared-error loss [P]. That such critical points attract training is argued by appeal to prior work rather than proved, and gives a geometric explanation of the sparsity bias of MLPs [A]. Kohn et al. (2026) prove that for large activation degree the critical points of the parameterization of deep monomial MLPs are *exactly* the subnetworks, and present this as a justification of an implicit Occam’s razor via singular learning theory [prelim.]. In polynomial CNNs the parameterization is an isomorphism almost everywhere with nodal singularities, and the number of critical points of the squared loss is given explicitly (Shahverdi, Marchetti, and Kohn 2025) [P].

**$\Pi$-nets and Hadamard products.** $\Pi$-nets express a polynomial of the input through coupled CP decompositions of its coefficient tensors (Chrysos et al. 2020). Their NTK has slower eigenvalue decay than that of ReLU networks, giving a weaker low-frequency spectral bias and better extrapolation in the lazy regime (Choraria et al. 2022; Y. Wu et al. 2022). Explicit complexity and Lipschitz control improves them (Z. Zhu et al. 2022). Their rich-regime bias, presumably toward low coupled-CP rank, is open.

**Links to singular learning theory.** In singular models, the Bayes free energy expansion has the learning coefficient $\lambda$ (real log canonical threshold) in place of $d/2$ (Watanabe 2009). For reduced-rank regression (two-layer linear networks), $\lambda$ is known exactly and is smaller for lower-rank truths (Aoyagi and Watanabe 2005). That neural networks are singular is argued to be a feature, not a bug (Murfet et al. 2023). Whether the ordering of singular strata by $\lambda$ coincides with the order in which small-initialization GD visits them is open (App. J).

## Appendix E. Tensor networks

**Formats and ranks.** For $W\in\mathbb{R}^{d_1\times\dots\times d_N}$ and a mode subset $I$, let $[\![W;I]\!]$ be the matricization with rows indexed by $I$. Then:

- *CP*: $W=\sum_{r=1}^R w_r^1\otimes\dots\otimes w_r^N$; the CP rank is the minimal $R$. Rank-$\le R$ sets are not closed, so border rank is the natural algebraic invariant.

- *Tucker*: $W=\mathcal G\times_1U_1\cdots\times_NU_N$; the multilinear rank is $(\operatorname{rank}[\![W;\lbrace n\rbrace ]\!])_n$.

- *Tensor train (TT) or MPS*: $W(i_1,\dots,i_N)=G_1(i_1)\cdots G_N(i_N)$ with matrices $G_k(i_k)$; the TT ranks (bond dimensions) are $(\operatorname{rank}[\![W;\lbrace 1..k\rbrace ]\!])_k$.

- *Hierarchical Tucker (HT) / tree tensor network*: cores on a dimension tree $T$; the HT ranks are $(\operatorname{rank}[\![W;\nu]\!])_{\nu\in T}$. Tucker is the star tree, and TT is the linear (caterpillar) tree.

- *Tubal*: factorizations under the t-product, with tubal rank.

The separation rank of $f$ with respect to $(I,I^c)$ is the minimal $R$ in $f(x)=\sum_{r\le R}g_r(x_I)h_r(x_{I^c})$; for convolutional arithmetic circuits it equals $\operatorname{rank}[\![\mathcal A;I]\!]$ of the coefficient tensor (N. Cohen and Shashua 2017). The entanglement entropy across $(I,I^c)$ is bounded by $\log\operatorname{rank}[\![W;I]\!]$, so a bias toward low node ranks is a bias toward low entanglement.

**Two readings of “TTN”.** We cover both. As *tree tensor networks*, TTNs are hierarchical Tucker decompositions; the relevant implicit-bias results are those for hierarchical tensor factorization (Razin, Maman, and Cohen 2022), and Tucker and TT are special trees. As *tensor-train networks*, i.e. TT/MPS models and TT-compressed layers (Novikov et al. 2015; Stoudenmire and Schwab 2016), the only direct implicit-bias evidence is empirical (Milanesi et al. 2021). The local-component dynamics of Razin, Maman, and Cohen (2022) are stated for an arbitrary mode tree, hence also for the caterpillar tree; whether they transfer to the standard TT/MPS core parameterization, which differs from the hierarchical factorization’s, has not been shown.

| Format                     | Corresponding architecture                                                                                                                                                                 | Implicit-bias status                                                                                                                              |
|:---------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|
| CP                         | shallow convolutional arithmetic circuit (N. Cohen, Sharir, and Shashua 2016)                                                                                                              | greedy low CP rank ([P] rank one, [E]) (Razin, Maman, and Cohen 2021); polynomial growth with depth (Hariz et al. 2022)                       |
| Tucker                     | deep Tucker factorization                                                                                                                                                                  | low multilinear rank via core sparsity [P] (Hariz et al. 2024); [E] (Milanesi et al. 2021)                                                    |
| Hierarchical Tucker (tree) | deep ConvAC with pooling geometry = tree (N. Cohen, Sharir, and Shashua 2016; N. Cohen and Shashua 2017); generalized to ReLU convnets (N. Cohen and Shashua 2016)                         | low HT rank $\Rightarrow$ locality [P] (Razin, Maman, and Cohen 2022); entanglement criterion (Alexander et al. 2023; Levine et al. 2018, 2019) |
| Tensor train / MPS         | multiplicative RNNs (Khrulkov, Novikov, and Oseledets 2018); MPS classifiers (Stoudenmire and Schwab 2016); TT layers (Novikov et al. 2015); probabilistic TN models (Glasser et al. 2019) | empirical only (Milanesi et al. 2021)                                                                                                             |
| Tubal                      | t-product factorization                                                                                                                                                                    | low tubal rank [P] (Karnik et al. 2024)                                                                                                         |

*Table 3.* Tensor formats, the architectures they correspond to, and what is known about their implicit bias.

**Theorem E.1** (CP component dynamics). For $W=\sum_rW_r$ with $W_r=\otimes_nw_r^n$ trained by gradient flow on $\ell(W)$ from balanced initialization,

$$
\tfrac{d}{dt}\|W_r\|=N\|W_r\|^{2-2/N}\big\langle-\nabla\ell(W),W_r/\|W_r\|\big\rangle .
$$

Small components therefore barely move while large ones grow, producing greedy, incremental rank-one additions. If tensor completion has a rank-one solution, then under technical conditions small-initialization GD converges to it. [P] (Razin, Maman, and Cohen 2021)

Higher-rank greedy behavior is shown empirically, and the tendency strengthens as initialization shrinks (Razin 2024). In *deep* CP factorizations the low-rank effect grows polynomially with factor depth, compared with at most quadratically in matrix and shallow-tensor settings (Hariz et al. 2022). For orthogonally decomposable tensors, a modified gradient flow follows a deflation process and recovers all components (Ge et al. 2021); beyond the lazy regime, over-parameterized tensor decomposition needs $O^*(r^{2.5\ell}\log d)$ components, whereas lazy training needs $\Omega(d^{\ell-1})$ (X. Wang et al. 2020) [P]. Deep Tucker factorization induces structured sparsity of the core and hence low multilinear rank (Hariz et al. 2024), and GD from small random initialization on tubal factorizations converges toward low tubal rank (Karnik et al. 2024) [P]. For hierarchical tensor factorization, Razin, Maman, and Cohen (2022) track local components at each node of the tree; their norms obey power-law ODEs like those in Theorem E.1, giving incremental learning of hierarchical rank. They interpret low hierarchical rank as *locality*, and show that a regularizer promoting high separation rank across distant partitions improves modern CNNs on non-local tasks [P][E]. Locally connected networks can efficiently fit data if and only if the data tensor has low entanglement across the canonical partitions (Alexander et al. 2023) [P], connecting implicit bias to data suitability.

**Remark E.2** (Unified exponent). Across matrix factorization (depth $N$), CP (order $N$), deep CP and HT, multilinearity of degree $k$ in the parameters gives component growth $\propto\|c\|^{2-2/k}$. This is why diagonal networks, DLNs, PNNs and tensor networks share incremental, saddle-to-saddle behavior. Geometrically, small-initialization GD climbs the rank stratification (secant varieties, subspace varieties, TT/HT varieties, subnetwork strata) from the bottom [A].

## Appendix F. ReLU networks

### F.1 Homogeneous networks and exponential-type losses

Let $f(x;\theta)$ be $L$-homogeneous in $\theta$, i.e. $f(x;c\theta)=c^Lf(x;\theta)$ for $c\gt 0$. Bias-free ReLU and leaky-ReLU networks of depth $L$ are $L$-homogeneous. Let $\ell(u)=e^{-u}$ or $\log(1+e^{-u})$ and $\mathcal L(\theta)=\frac1n\sum_i\ell(y_if(x_i;\theta))$.

**Theorem F.1** (Margin maximization for homogeneous networks). Assume $f$ is $L$-homogeneous and locally Lipschitz with a chain rule for the Clarke subdifferential (true for ReLU networks), and that gradient flow (or GD with small enough steps) reaches a time $t_0$ with $\mathcal L(\theta(t_0))\lt \ell(0)/n$, so all training points are classified correctly. Then: (i) $\mathcal L(\theta(t))\to0$ and $\|\theta(t)\|\to\infty$, and a smoothed version of the normalized margin $\gamma(\theta)=\min_iy_if(x_i;\theta)/\|\theta\|^L$ is non-decreasing; (ii) every limit point $\bar\theta$ of $\theta(t)/\|\theta(t)\|$ is, after rescaling, a KKT point of

$$
\min_\theta\ \tfrac12\|\theta\|_2^2\quad\text{s.t.}\quad y_if(x_i;\theta)\ge1\ \ \forall i. \tag{P}
$$

[P] (Lyu and Li 2020). If in addition $f$ is definable in an o-minimal structure (true for ReLU networks), $\theta(t)/\|\theta(t)\|$ converges and the gradient aligns with the parameter direction [P] (Ji and Telgarsky 2020).

**Remark F.2** (What the theorem does not say). KKT points of (P) need not be local or global maximizers of the margin. In fully connected depth-2 ReLU networks, and also in some sparse and diagonal linear networks, the KKT point reached may not even be a local optimum of (P) [P] (Vardi, Shamir, and Srebro 2022); see Vardi (2023) for a survey. The theorem also says nothing about *which* KKT point is reached; that depends on initialization and on the early dynamics.

Several extensions exist. Directional convergence and margin results extend beyond homogeneity, to networks with residual or other non-homogeneous structure (Y. Cai et al. 2025) [P]. For *quasi-homogeneous* models, which cover networks with biases, residual connections and normalization layers, gradient flow still maximizes a margin, but the margin norm is *asymmetric*: it favors a subset of the parameters, which can degrade robustness and gives one mechanism for neural collapse [P] (Kunin et al. 2023). Steepest descent with respect to a general norm gives the corresponding $\|\cdot\|$-margin KKT points (Tsilivis et al. 2025) (Theorem B.3).

**Parameter-space and function-space margins.** For a two-layer network $f(x)=\sum_ja_j\sigma(w_j^\top x)$ with a positively homogeneous $\sigma$, the rescaling $(a_j,w_j)\mapsto(ca_j,w_j/c)$ leaves $f$ unchanged, and

$$
\min\Big\lbrace \tfrac12\sum_j(a_j^2+\|w_j\|^2): f_\theta=f\Big\rbrace =\min\sum_j|a_j|\|w_j\| ,
$$

which is the path or variation norm. A KKT point of (P) is therefore a first-order stationary point of the $\mathcal F_1$ max-margin problem [A]. In the infinite-width limit, Chizat and Bach (2020) prove that gradient flow on the logistic loss converges to a max-margin classifier in the non-Hilbertian variation-norm ($\mathcal F_1$, Barron-type) space, under technical conditions including convergence of the Wasserstein gradient flow [P]; in the lazy (kernel) regime one gets instead the RKHS max-margin classifier. The $\mathcal F_1$ space adapts to low-dimensional structure in a way RKHS norms do not (Bach 2017), which is the formal reason feature learning matters.

### F.2 Two-layer networks: what the KKT point looks like

- *Symmetric, linearly separable data.* Gradient flow on two-layer leaky-ReLU networks from small initialization reaches the *global* max-margin network regardless of width, and that network is effectively linear. A small data perturbation can instead make GF converge to a linear classifier with a suboptimal margin [P] (Lyu et al. 2021). Early in training, neurons align with a few data-determined directions; this is the mechanism behind the simplicity bias.

- *Nearly orthogonal data* ($\min_i\|x_i\|^2\gtrsim Cn\max_{i\ne j}|\langle x_i,x_j\rangle|$, typical in high dimension). For leaky ReLU with a fixed second layer, any KKT point of (P) has rank at most two and a linear decision boundary, and GD from small initialization quickly reaches low stable rank [P] (Frei, Vardi, Bartlett, Srebro, and Hu 2023). For GD (not GF), the stable rank converges to one for leaky ReLU and stays bounded for ReLU, and all training points reach the same normalized margin [P] (Kou, Chen, and Gu 2023).

- *Rank.* For most size-two datasets, gradient flow on ReLU networks does not minimize rank, even approximately. Sufficiently deep ReLU networks are provably biased toward low rank in several settings, via the KKT characterization [P] (Timor, Vardi, and Shamir 2023).

- *Number of linear regions.* With labels given by the sign of a width-$r$ univariate teacher, GF on a shallow student reaches perfect training accuracy with $O(r)$ linear regions; the authors’ slides give at most $32r+67$. The proof uses the KKT conditions *constructively*: too many student pieces inside one teacher piece would violate them [P] (Safran, Vardi, and Lee 2022).

### F.3 Square loss and regression

For the square loss there may be no explicit regularizer to characterize. For a single ReLU neuron, the implicit regularization of GF cannot be written as any explicit function of the parameters, though it can be approximated; for depth-2 networks the same holds apart from balancedness [P] (Vardi and Shamir 2021). Two lines of work describe what happens instead.

**Min-norm (explicit) characterizations.** For univariate functions represented by unbounded-width one-hidden-layer ReLU networks, the minimal Euclidean weight norm is

$$
R(f)=\max\Big(\int|f''(x)|\,dx,\ |f'(-\infty)+f'(+\infty)|\Big),
$$

so min-norm interpolants are linear splines [P] (Savarese et al. 2019). In several dimensions $R(f)$ is a Radon-domain total-variation norm (Ongie et al. 2020); finite-width networks solve the corresponding Banach-space problems, with weight decay and the path norm as regularizers (Parhi and Nowak 2021); deep ReLU networks solve compositions of such problems, whose solutions are deep ridge splines with skip connections and rank-bounded weights (Parhi and Nowak 2022); and weight-decay training of two-layer ReLU networks has an exact convex group-lasso reformulation (Pilanci and Ergen 2020) [P]. These results characterize *explicit* regularization. They describe GD’s implicit bias only where GD provably reaches a min-norm interpolant [A].

**Dynamics.** Small initialization produces quantization and early neuron alignment (Maennel, Bousquet, and Gelly 2018) [E]. With 1-D inputs, the relative scale of the layers selects between a kernel regime that yields curvature-minimizing (cubic-spline) interpolants and an adaptive regime biased toward linear splines with knots at the data [P] (Williams et al. 2019). For orthogonal inputs with small initialization, GF reaches zero loss and converges to the minimum-variation-norm interpolant, through quantitatively described alignment and saddle-to-saddle phases [P] (Boursier, Pillaud-Vivien, and Flammarion 2022). Early alignment is a two-edged sword: it induces sparse representations, but on a simple example overparameterized networks with small initialization fail to interpolate, even with infinitely many neurons and infinite training time [P] (Boursier and Flammarion 2025a). For well-separated data, Min, Mallada, and Vidal (2024) bound the time for all neurons of a small-initialization two-layer ReLU network to align with the data, after which the loss decays as $O(1/t)$ and the first-layer weights are approximately low-rank [P]. Beyond an “optimization threshold” ($n\gtrsim d^3\log d$), the learned function approximates the ordinary least-squares solution regardless of width, i.e. a simpler, non-interpolating solution that can improve test loss [P] (Boursier and Flammarion 2025b).

**Stability and large step sizes.** Stable minima of GD with a fixed step size (not necessarily interpolating) in univariate ReLU networks have bounded weighted first-order total variation, giving a near-optimal MSE rate $\tilde O(n^{-4/5})$ inside the data support [P] (Qiao et al. 2024). For multivariate two-layer networks, stable minima still generalize, but at rates that degrade exponentially with dimension (upper bound roughly $n^{-1/(2d+4)}$); the lower bound uses “neural shattering”, i.e. boundary-localized, rarely active neurons with large weights. This separates flatness from weight decay, which does not suffer the curse [P] (Liang et al. 2025). The function-space view of minima stability is developed by Mulayoff, Michaeli, and Soudry (2021). For min-norm univariate interpolators of noisy data, overfitting is tempered for $L_p$ losses with $p\lt 2$ and catastrophic for $p\ge2$ [P] (Joshi, Vardi, and Srebro 2024).

### F.4 Depth: bottleneck rank and neural collapse

For fully connected networks with homogeneous nonlinearities, the representation cost of $L_2$-regularized networks converges, as depth grows, to a notion of rank for nonlinear functions (the bottleneck rank $R^{(0)}$). Very deep networks tend toward approximately rank-one solutions, while a range of depths that grows with $n$ recovers the true rank [P] (Jacot 2023b). Finite-depth corrections add a regularity term $R^{(1)}$, giving a trade-off between low-dimensional features and smoothness. As $L\to\infty$ most hidden representations are approximately $R^{(0)}(f)$-dimensional, and most weight matrices have $R^{(0)}(f)$ singular values near one while the rest shrink as $O(L^{-1/2})$ [P] (Jacot 2023a). Empirically and with supporting theory, mini-batch SGD with weight decay is biased toward low-rank weight matrices, more strongly with smaller batches, larger steps or more weight decay; weight decay is necessary, and the link to test accuracy is marginal (Galanti et al. 2024) [P][E].

Neural collapse is the classifier-end case of this geometry: in the terminal phase of training, within-class variability of last-layer features collapses and class means form a simplex equiangular tight frame [E] (Papyan, Han, and Donoho 2020). In the unconstrained features model, strongly collapsed configurations are global minimizers (Mixon, Parshall, and Pi 2022). In the *deep* unconstrained features model, however, deep neural collapse stops being optimal once there are more than two layers or more than two classes, because the low-rank bias of multi-layer regularization finds even lower-rank solutions, which GD reaches [P][E] (Súkeník, Mondelli, and Lampert 2024). Wide networks with a pyramidal topology trained by GD with weight decay provably exhibit within-class collapse, given low training error and balanced final linear layers [P] (Jacot et al. 2025).

### F.5 Simplicity, spectral and staircase biases

- *Spectral or frequency bias*: networks fit low frequencies first [E] (Rahaman et al. 2019; Xu et al. 2020).

- *Incremental complexity*: SGD first learns functions well explained by a linear classifier, then increases complexity [E] (Kalimeris et al. 2019).

- *Extreme simplicity bias*: networks can rely exclusively on the simplest predictive feature and ignore more complex ones, which hurts robustness [E] (H. Shah et al. 2020).

- *Parameter–function map*: the prior induced by random parameters is heavily biased toward simple functions, and SGD approximately samples from it [E][A] (Valle-Pérez, Camargo, and Louis 2019; Mingard et al. 2021).

- *Leap complexity*: for sparse functions on the hypercube, SGD on two-layer networks learns in a saddle-to-saddle fashion whose time is governed by the leap complexity of the target’s support [P] (Abbe, Boix-Adsera, and Misiakiewicz 2023); on unseen parts of the domain, several models learn a minimal-degree interpolator (Abbe et al. 2023).

### F.6 Grokking as a transition between implicit biases

Grokking (generalization long after memorization) was observed in small transformers on algorithmic tasks, with weight decay the most effective intervention [E] (Power et al. 2022). Several implicit-bias accounts exist. In the norm account, training loss is L-shaped and test loss U-shaped in weight norm, and grokking follows from a large initialization norm decaying toward a “Goldilocks” norm [E][A] (Ziming Liu, Michaud, and Tegmark 2023). In the lazy-to-rich account, grokking is the transition from kernel to feature-learning dynamics (T. Kumar et al. 2024). For homogeneous networks with large initialization and small weight decay, training first fits with the kernel predictor and then sharply switches to the min-norm or max-margin predictor; this can also give “misgrokking” [P] (Lyu et al. 2024).

### F.7 Mean-field and parameterization regimes

Mean-field limits describe two-layer networks as Wasserstein gradient flows of a measure (S. Mei, Montanari, and Nguyen 2018; Chizat and Bach 2018). The Tensor Programs analysis identifies the maximal-update parameterization ($\mu$P), which keeps every layer in the feature-learning regime at infinite width, and shows that within a natural class of parameterizations an infinite-width limit either learns features or follows kernel gradient descent, but not both (Greg Yang and Hu 2021). Whether a given implicit-bias theorem applies depends on which of these regimes a training run is in (Appendix C, “lazy versus rich”).

### F.8 Robustness and privacy consequences

Implicit bias has costs. The same bias that gives good generalization in two-layer ReLU networks trained on high-dimensional clustered data can yield non-robust solutions [P] (Frei, Vardi, Bartlett, and Srebro 2023). Gradient methods on two-layer networks provably converge to non-robust networks even when robust ones exist [P] (Vardi, Yehudai, and Shamir 2022). Because the KKT conditions of (P) write the parameters as a combination of gradients at training points, training data can be reconstructed from trained parameters [E][A] (Haim et al. 2022). These are early examples of an implicit bias having a direct safety-relevant consequence.

## Appendix G. Transformers

### G.1 Attention as max-margin token selection

**Setup.** Each example has tokens $X_i\in\mathbb{R}^{T\times d}$ (rows $x_{it}$), a query token $z_i$, a label $Y_i\in\lbrace \pm1\rbrace $ and a head $v$. The model is $f(X_i)=v^\top X_i^\top\mathbb S(X_iWz_i)$, where $\mathbb S$ is the softmax; prompt tuning replaces $Wz_i$ by a trainable $p$. The loss is $\frac1n\sum_i\ell(Y_if(X_i))$ with $\ell$ decreasing (e.g. logistic). Token scores are $\gamma_{it}=Y_iv^\top x_{it}$, and the optimal token is $\alpha_i=\mathop{\mathrm{arg\,max}}_t\gamma_{it}$.

**Definition G.1** (Att-SVM).

$$
W^{\mathrm{mm}}=\mathop{\mathrm{arg\,min}}_W\|W\|\quad\text{s.t.}\quad(x_{i\alpha_i}-x_{it})^\top Wz_i\ge1\quad\forall t\ne\alpha_i,\ i\in[n],
$$

with $\|\cdot\|=\|\cdot\|_F$ for the direct parameterization.

**Theorem G.2** (Attention implicit bias; informal composite). In the one-layer setting above, with token-score separability, logistic-type loss and small step sizes:

1.  The regularization path and GD started in a cone around a locally optimal direction satisfy $\|W_t\|\to\infty$ and $W_t/\|W_t\|\to W^{\mathrm{mm}}/\|W^{\mathrm{mm}}\|$ for the Frobenius Att-SVM. Convergence is local in general, and the softmax converges to hard (one-hot) attention [P] (Ataee Tarzanagh, Li, Zhang, et al. 2023).

2.  Training the factorized pair $(K,Q)$ with $W=KQ^\top$ converges in direction to the Att-SVM with the *nuclear* norm. Over-parameterization makes the SVM feasible and so helps global convergence [P] (Ataee Tarzanagh, Li, Thrampoulidis, et al. 2023). For gradient flow on the exponential loss with separately trained key and query matrices, reaching minimal loss implies minimizing $\|W_KW_Q^\top\|_*$, assuming the singular spaces are aligned with the data at initialization [P] (Sheen et al. 2024).

3.  In data settings where convergence is global, there are finite-time rates of directional convergence; normalized GD and Polyak step sizes speed it up, and the restriction to a fixed linear decoder can be removed. The polynomial rate relies on nearly orthogonal tokens [P] (Vasudeva, Deora, and Thrampoulidis 2025).

4.  Mirror descent with an $\ell_p$ potential converges in direction to the $\ell_p$-norm Att-SVM, at a logarithmic rate but without the near-orthogonality assumption [P] (Julistiono, Ataee Tarzanagh, and Azizan 2026).

*Assumptions and limits.* These results cover one layer, a single query or prompt token, a fixed or linear head, and no MLP, residual stream or LayerNorm; the norm diverges, so finite-time behavior is only partly characterized. The notes found no verified result proving max-margin token selection for multi-layer attention with residual streams, and no multi-head SVM characterization (multi-head attention has optimization and generalization guarantees, (Deora et al. 2024)).

**Next-token prediction with attention.** GD on one self-attention layer for next-token prediction implements hard retrieval followed by soft composition. Priority among tokens comes from the strongly connected components (SCCs) of a token-priority graph built from the data. The weights decompose as $W_t\approx C_t\,W^{\mathrm{svm}}+W^{\mathrm{fin}}$ with $C_t\to\infty$, where $W^{\mathrm{svm}}$ solves a graph SVM (margin across SCCs, equality within an SCC) and $W^{\mathrm{fin}}$ is a finite component within SCCs [P] (Yingcong Li et al. 2024). For one-layer transformers on “even pairs” and parity tasks, training has two phases: rapid growth of attention, then convergence of the linear layer’s direction to a max-margin separator, with loss decreasing as $O(1/t)$ [P] (R. Huang, Liang, and Yang 2025).

### G.2 Next-token prediction (NTP): finite part plus margin part

**Theorem G.3** (NTP implicit bias in linear models). Let contexts $j=1,\dots,m$ have fixed embeddings $h_j\in\mathbb{R}^d$, frequencies $\pi_j$, and next-token distributions $\hat p_j$ with support $S_j$; logits are $Wh_j$. Call the data *NTP-compatible* if some $W$ matches all in-support log-odds, $(e_z-e_{z'})^\top Wh_j=\log(\hat p_{j,z}/\hat p_{j,z'})$ for $z,z'\in S_j$, and *NTP-separable* if some $W$ gives zero in-support differences and margin at least one against all out-of-support tokens. If both hold (e.g. $d\gt m$ with linearly independent $h_j$), the infimum of cross-entropy equals the empirical conditional entropy and is not attained. GD then satisfies $\|W_k\|\to\infty$,

$$
W_k\approx W^\star+\|W_k\|\,\frac{W^{\mathrm{mm}}}{\|W^{\mathrm{mm}}\|},
$$

where $W^{\mathrm{mm}}$ is the minimum-Frobenius-norm solution of the NTP-SVM and $W^\star$ is the unique finite matrix in the in-support-difference subspace that matches the log-odds [P] (Thrampoulidis 2024).

So cross-entropy training splits the parameters into a *finite* part that fits the ratios of what must be mixed and a *diverging* part that separates the support from everything else. With unconstrained context embeddings, NTP favors logits with a sparse plus low-rank structure: the sparse part captures co-occurrence frequencies, while the low-rank part, which dominates late in training, depends only on the sparsity pattern of the co-occurrence matrix; contexts followed by the same next-token set collapse in a suitable subspace [P][E] (Zhao et al. 2024). NTP implicitly factors a centered support matrix through its SVD, which ties the geometry of semantics to co-occurrence structure (Zhao and Thrampoulidis 2025) [prelim.]. Neural-collapse properties appear in small causal language models and track generalization, although language-model training violates the usual collapse conditions [E] (R. Wu and Papyan 2024). In a latent binary-concept model, linear representations arise from log-odds matching and, when that fails, from the implicit bias of GD, which also makes independent concepts nearly orthogonal [P][E] (Jiang et al. 2024). The softmax bottleneck (log-probability matrices of rank at most $d+1$, (Z. Yang et al. 2018)) is the expressivity constraint against which these biases act.

### G.3 Simplicity, sensitivity and degree

Randomly initialized and trained transformers are biased toward low-sensitivity Boolean functions, more than LSTMs: they learn sparse parities well but struggle with full parity [E] (Bhattamishra et al. 2023). A landscape explanation: transformers whose output is sensitive to many input positions occupy isolated, very sharp regions of parameter space, so fitting high-sensitivity functions requires large weights or blow-up; this concerns which minima exist, not a proof that GD avoids them [P] (Hahn and Rofin 2024). Low sensitivity correlates with robustness and flatness across modalities [E] (Vasudeva et al. 2025). On unseen parts of the Boolean cube, random-feature models and diagonal linear networks provably learn a minimum-degree interpolator, and transformers do so empirically [P][E] (Abbe et al. 2023). Transformers trained by masked language modeling learn token interactions of increasing order [E] (Rende et al. 2024), and networks including LLMs first match low-order statistics of the data and only later higher-order ones [E] (Belrose et al. 2024). Off-support extrapolation by minimal degree or sensitivity is exactly the question of what a model does where training did not constrain it, which is the formal core of goal misgeneralization (Section 4).

### G.4 Training dynamics

- *Incremental rank*: the difference between trained and initial weights increases in rank over training; proved for diagonal weights and small initialization, observed in vision and language transformers [P][E] (Boix-Adsera et al. 2023).

- *Scan and snap*: in one-layer NTP, attention progressively concentrates on distinctive key tokens and then nearly freezes in a learning-rate-controlled phase transition [P] (Tian et al. 2023).

- *Associative memories*: weight matrices act as sums of outer products written by gradient steps; global bigrams are learned first and induction mechanisms later [E][A] (Bietti et al. 2023).

- *Induction heads and phase changes*: a phase change coincides with induction-head formation and a jump in in-context learning [E] (Olsson et al. 2022); formation depends on three interacting subcircuits (Singh et al. 2024); nested nonlinearities give a plateau followed by a cliff (Reddy 2024).

- *Rank collapse*: pure attention without skip connections loses rank doubly exponentially with depth; skip connections prevent this [P] (Dong, Cordonnier, and Loukas 2021).

- *Stagewise development*: the local learning coefficient tracks developmental stages in small transformers [E] (Hoogland et al. 2025).

### G.5 In-context learning as an implicit bias

One linear self-attention (LSA) layer can implement one GD step on in-context least squares, and trained LSA weights match this construction [E] (von Oswald et al. 2023). The global minimizer of the one-layer LSA in-context loss with $x\sim\mathcal N(0,\Sigma)$ is one step of *preconditioned* GD [P] (Ahn et al. 2023), and with isotropic covariates one GD step is optimal (Mahankali, Hashimoto, and Ma 2024). Gradient flow from a structured initialization reaches the global minimum, whose predictor on a test prompt of length $M$ is $\hat y_q=x_q^\top\Gamma^{-1}\frac1M\sum_{i=1}^My_ix_i$ with $\Gamma=(1+\frac1N)\Lambda+\frac1N\operatorname{tr}(\Lambda)I$, $N$ being the training prompt length; it is robust to some task shifts but brittle to covariate shift [P] (R. Zhang, Frei, and Bartlett 2024). These results concern which in-context algorithm *training selects*, so they are implicit-bias results about learned algorithms.

Data diversity changes the selected algorithm. Below a task-diversity threshold the transformer behaves like the Bayes estimator for the finite pretraining task set; above it, like ridge regression [E] (Raventós et al. 2023). Emergent ICL can be transient and give way to in-weights learning [E] (Singh et al. 2023). With intermediate diversity, models first behave like ridge regression and then specialize, interpreted as Bayesian internal model selection with complexity measured by the local learning coefficient [E] (Carroll et al. 2025) [prelim.]. A hierarchical Bayesian model of strategy selection predicts transformer outputs through training via a loss–complexity trade-off [E] (Wurgaft et al. 2025).

### G.6 Optimizers

For linear models and steepest-descent proxies, Adam and sign descent favor $\ell_\infty$ geometry and Muon favors spectral-norm geometry (Table 2). Heavy-tailed class imbalance in language data is one reason Adam beats GD on language models [E] (Kunstner et al. 2024). Steepest descent in modular norms gives a common language for these optimizers (Bernstein and Newhouse 2024), and adaptive methods operate at an adaptive edge of stability (J. M. Cohen et al. 2022). If attention optimization reduces to an Att-SVM, Adam should favor entrywise-$\ell_\infty$ solutions and Muon spectral ones; the notes found no attention-specific theorem for either [A].

### G.7 Grokking, reversal and out-of-context reasoning

In the modular-addition transformer, the trained circuit embeds inputs with a few Fourier frequencies, and progress measures show memorization, circuit formation and cleanup phases, with cleanup driven by weight decay [E] (Nanda et al. 2023). Grokking occurs when the generalizing circuit is slower to learn but more “efficient” (larger logits per unit parameter norm), so weight decay favors it; this predicts “ungrokking” and “semi-grokking” [E][A] (Varma et al. 2023). Max-margin one-hidden-layer solutions for modular addition and other group tasks use Fourier features or irreducible representations, linking the circuit directly to implicit margin maximization [P] (Morwani et al. 2024).

LLMs fine-tuned on “A is B” fail to learn “B is A” [E] (Berglund et al. 2024). Training-dynamics analyses of bilinear models and one-layer transformers show why: increasing the weights from A to B need not increase the weights from B to A, and such models fail to conclude “A$\to$C” from “A$\to$B” and “B$\to$C” without chain of thought [P] (Hanlin Zhu et al. 2024). Fine-tuning on new facts produces both correct generalization and hallucination through one mechanism, out-of-context reasoning (OCR). A one-layer attention-only transformer with *factorized* output and value matrices learns a synthetic OCR task while one with combined weights cannot, which the authors attribute to GD’s bias toward a small nuclear norm of the combined matrix [P][E] (Y. Huang et al. 2025). Out-of-context reasoning in LLMs is also documented empirically (Berglund et al. 2023; Treutlein et al. 2024). Because OCR can let models infer facts or policies never stated together, this mechanism is directly relevant to alignment (Section 4).

## Appendix H. Reinforcement learning

### H.1 Linear temporal-difference learning: three elementary facts

The propositions below are elementary derivations recorded in the notes. They are consistent with the cited literature but are stated here in our own notation, and the attributions say which paper each matches. Let $\Phi\in\mathbb{R}^{n\times d}$ be current-state features, $\Phi'$ next-state features, $D=\mathrm{diag}(\mu)$ the on-policy weighting, $P$ the transition matrix under $\pi$, and $\gamma\in[0,1)$.

**Proposition H.1** (TD is not a gradient flow). Expected semi-gradient TD(0) with linear features is $\dot\theta=b-A\theta$ with $b=\Phi^\top DR$ and

$$
A=\Phi^\top D(I-\gamma P)\Phi .
$$

$A$ is non-symmetric unless $P$ is self-adjoint in $\langle\cdot,\cdot\rangle_D$ (a reversible chain), so in general there is no potential whose gradient flow TD follows; convergence requires $\mathrm{Re}\,\mathrm{spec}(A)\gt 0$. Supervised regression instead has the symmetric PSD matrix $\Phi^\top D\Phi$.

This is the linear form of the deadly triad and is consistent with the geometric conditions for nonlinear TD of Brandfonbrener and Bruna (2020) and the reversibility assumption of Tang and Munos (2023). The supervised implicit-bias machinery (Bregman potentials, max-margin limits, conserved quantities of gradient flows) therefore does not transfer automatically.

**Proposition H.2** (Reversed spectral ordering). In the tabular case with $D=I$ and symmetric $P=\sum_i\lambda_iu_iu_i^\top$, the value error $e=V-V^\pi$ obeys $\dot e=-(I-\gamma P)e$, so the component along $u_i$ decays at rate $1-\gamma\lambda_i$. Smooth eigenvectors ($\lambda_i\approx1$) are learned slowest, at rate $\approx1-\gamma$, and non-smooth ones ($\lambda_i\le0$) fastest.

This matches the empirical finding that TD fits non-smooth components of the value function early and generalizes between states less well than policy gradient or randomly initialized networks (Lyle et al. 2022). It runs opposite to the supervised spectral bias of neural networks (Appendix F), which is consistent with the observation that neural value functions underfit the high-frequency components TD targets need (Ge Yang, Ajay, and Agrawal 2022).

**Proposition H.3** (Over-parameterized linear TD selects its own interpolant). Take $n$ sampled transitions with rewards $r$, $d\gt n$, and $\Phi$ of full row rank. Gradient descent on semi-gradient TD from $\theta_0=0$ keeps $\theta\in\mathrm{range}(\Phi^\top)$. Writing $\theta=\Phi^\top\alpha$, $K=\Phi\Phi^\top$ and the asymmetric cross-kernel $K'=\Phi'\Phi^\top$, the dynamics are $\dot\alpha=r-(K-\gamma K')\alpha$. They converge if and only if $\mathrm{spec}(K-\gamma K')$ lies in the open right half-plane, in which case

$$
\theta_{\mathrm{TD}}=\Phi^\top(\Phi\Phi^\top-\gamma\Phi'\Phi^\top)^{-1}r .
$$

Residual minimization, i.e. GD on $\|r-(\Phi-\gamma\Phi')\theta\|^2$ from zero, instead stays in $\mathrm{range}((\Phi-\gamma\Phi')^\top)$ and converges to

$$
\theta_{\mathrm{RM}}=(\Phi-\gamma\Phi')^\top\big[(\Phi-\gamma\Phi')(\Phi-\gamma\Phi')^\top\big]^{-1}r .
$$

Both satisfy the sample Bellman equations, but they are different minimum-norm interpolants.

*Proof sketch.* Only current-state gradients $\Phi^\top(\cdot)$ enter the semi-gradient update, which gives the range claim. Substituting $\theta=\Phi^\top\alpha$ and using injectivity of $\Phi^\top$ gives the $\alpha$-dynamics, a linear ODE with matrix $-(K-\gamma K')$. The residual-minimization case is ordinary min-norm least squares with design $\Phi-\gamma\Phi'$. $\square$

This agrees with C. Xiao et al. (2022): in the over-parameterized linear regime TD and fitted value iteration reach the same fixed point, which differs from residual minimization, and all three minimize the Euclidean norm subject to different constraints. In kernel form supervised learning solves $K\alpha=y$ while TD solves $(K-\gamma K')\alpha=r$; in the lazy regime $K$ is the NTK, and neural TD with over-parameterized two-layer networks converges to the projected-Bellman optimum without feature learning (Q. Cai et al. 2019).

### H.2 Representation learning under bootstrapping

**Two-layer linear TD.** With one-hot state inputs, $V(s)=w^\top We_s$, so the “learnable features plus linear head” models of the representation-dynamics literature are two-layer linear networks trained by semi-gradient TD, usually with a fixed, fast or ensembled head [A]. In this class:

- an ensemble of TD auxiliary tasks drives features toward eigenfunctions of $P^\pi$ (Lyle et al. 2021) [P];

- in reversible environments end-to-end TD reduces value error and representation dynamics follow the spectral decomposition of $P^\pi$ (Tang and Munos 2023) [P];

- TD-learned features converge to the top-$d$ invariant subspace of the transition matrix, unlike Monte Carlo or residual-gradient features (Le Lan et al. 2023) [P];

- under sparse reward, a continuous-time linear analysis shows the representation can collapse to zero (“capacity loss”), which motivates regressing features toward initialization (Lyle, Rowland, and Dabney 2022) [P][E];

- for off-policy stability, Schur and Krylov bases are the representations that keep TD convergent (Ghosh and Bellemare 2020) [P].

With zero or sparse reward, the dynamics $\dot\Phi=-(I-\gamma P)\Phi ww^\top$ shrink $\Phi$ and leave the slowest-decaying, top-eigenvalue subspace dominant. This single equation gives both collapse to zero and alignment with the top invariant subspace, depending on reward and normalization [A].

**Self-prediction and stop-gradient.** Non-collapse in bootstrapped self-predictive learning requires a faster predictor and semi-gradient (stop-gradient) updates, and in an idealized linear setting the dynamics perform a spectral decomposition of the transition matrix [P] (Tang et al. 2023); the analysis extends to histories and POMDPs (Ni et al. 2024). In deep linear JEPA-style self-distillation, depth makes the network suppress noisy features with low regression coefficients, while reconstruction objectives favor high-variance features [P] (Littwin et al. 2024). This is the closest exact deep-linear analysis of a bootstrapped objective, but it has no reward.

**Fitted Q-iteration and rank collapse.** Modeling the Q-function as a deep linear network trained by gradient descent within each fitted-Q iteration, A. Kumar et al. (2021) prove that bootstrapping reduces effective rank and observe that this “implicit under-parameterization” correlates with poor performance in offline and data-efficient RL [P][E]. A kernel analysis shows that repeatedly regressing onto one’s own bootstrapped predictions acts like self-distillation, which amplifies regularization (Mobahi, Farajtabar, and Bartlett 2020). In their deep-linear analysis, which builds on Arora, Cohen, Hu, et al. (2019), the low-rank bias of gradient descent within each fitting iteration is inherited by the next target $r+\gamma PQ_k$, so the rank drop compounds across iterations. The assumptions are gradient flow, full-batch GD, linear networks and an FQI outer loop, not online semi-gradient TD, and a large empirical study found that the link between effective rank and performance is not reliable across settings [E] (Gulcehre et al. 2022).

**DR3.** Applying the label-noise SGD model of implicit regularization (Blanc et al. 2020; Damian, Ma, and Lee 2021) to TD gives a regularizer that favors degenerate solutions with excessive aliasing: features at consecutive state-action pairs co-adapt. With identity noise covariance, the TD regularizer is $\sum_i\|\nabla_\theta Q(s_i,a_i)\|^2-\gamma\sum_i\nabla_\theta Q(s_i,a_i)^\top\nabla_\theta Q(s'_i,a'_i)$ (stop-gradient on the second factor); the first term is the supervised label-noise regularizer and the second rewards co-adaptation. The explicit fix, DR3, penalizes the feature dot product $\phi(s,a)^\top\phi(s',a')$ and improves offline RL substantially [P][E] (A. Kumar et al. 2022). The derivation inherits the approximations of the label-noise model.

**Learning curves, plasticity and feature learning.** Typical-case learning curves for linear TD show that semi-gradient noise from subsampled episodes produces long plateaus [P] (Bordelon et al. 2023). Deep RL agents overfit early experience (“primacy bias”), which resets of final layers fix [E] (Nikishin et al. 2022); plasticity loss is tied to curvature changes rather than to any single statistic such as rank [E] (Lyle et al. 2023); PPO agents also suffer feature-rank collapse and plasticity loss [E] (Moalla et al. 2024); and a 2026 paper links matrix-completion implicit bias to plasticity loss (Shin and Yun 2026). For finite-width two-layer ReLU critics on a constructed family of MDPs, an informative TD update picks up a quadratic Bellman signal and yields a useful representation [P] (S. Li et al. 2026) [prelim.]. The temporal-extrapolation bias of GD in linear RNNs (Cohen-Karlik et al. 2022) is the supervised ancestor of the LQR result below.

### H.3 Policy gradient and actor-critic

- *LQR.* For underdetermined linear–quadratic control with a linear controller trained by policy gradient on a few initial states, the implicit bias is *not* Euclidean min-norm, and the degree of extrapolation to unseen initial states depends on how much the system explores from the training states [P] (Razin, Alexander, et al. 2024). The theory covers a single-layer linear controller with deterministic dynamics; neural controllers are tested empirically.

- *Actor-critic.* The simplest actor-critic (linear softmax policy, TD critic, linear MDP, no regularization, no projections or exploration, a single trajectory) reaches an optimal policy and prefers *high-entropy* optimal policies. The actor update is written as explicit mirror descent [P] (Hu, Ji, and Telgarsky 2022).

- *Softmax PG.* With exact gradients, softmax PG converges at rate $\Theta(1/t)$ to a deterministic optimum, and entropy-regularized PG converges linearly [P] (J. Mei et al. 2020); tabular softmax PG and natural PG converge globally (Agarwal et al. 2021).

Two elementary facts organize these results [A]. First, natural PG or mirror descent from uniform logits gives $\pi_t\propto\pi_0\exp(\eta\sum_kQ_k)$, which along the path solves a KL-to-$\pi_0$-regularized linear objective; among optimal policies the limit is the KL-closest one, i.e. the maximum-entropy one if $\pi_0$ is uniform. This is the RL analogue of “minimum norm from initialization”, and it is the small-scale counterpart of the KL-minimality of RL fine-tuning (Appendix H.5). Second, vanilla softmax PG on a bandit with exact gradients obeys

$$
\dot\theta_a=\pi_a(r_a-\pi^\top r),
$$

so probability flows to the best arm and entropy decreases once that arm leads. This is the tabular root of entropy collapse in LLM RL, and of vanishing gradients when the policy puts little mass on rewarded outputs. No published paper analyzes PG or actor-critic with deep linear (factorized) policies or deep linear LQR controllers.

### H.4 Balancedness under non-gradient updates

**Proposition H.4** (Balancedness for product-structured updates; our derivation). Let $W_e=W_N\cdots W_1$ and suppose each factor evolves as

$$
\dot W_j=-\Big(\prod_{i\gt j}W_i\Big)^{\!\top}G(t)\Big(\prod_{i\lt j}W_i\Big)^{\!\top},\qquad j=1,\dots,N,
$$

for a *common* matrix $G(t)$ that need not be the gradient of any fixed loss. Then $W_{j+1}^\top W_{j+1}-W_jW_j^\top$ is constant in time for each $j$.

*Proof.* From the update,

$$
W_{j+1}^\top\dot W_{j+1}=-\Big(\prod_{i\gt j}W_i\Big)^{\!\top}G\Big(\prod_{i\lt j}W_i\Big)^{\!\top}W_j^\top=\dot W_jW_j^\top .
$$

Adding the transpose, $\frac{d}{dt}(W_{j+1}^\top W_{j+1})=\dot W_{j+1}^\top W_{j+1}+W_{j+1}^\top\dot W_{j+1}=W_j\dot W_j^\top+\dot W_jW_j^\top=\frac{d}{dt}(W_jW_j^\top)$. $\square$

Semi-gradient TD, Q-learning and policy gradient all have this form. For TD with $V=W_e\phi$, the targets are held fixed, so $G=-\sum_k\delta_k\phi_k^\top$ (TD errors times current features); for policy gradient with logits $z=W_ex$, $G=-\mathbb{E}[(e_a-\pi)A\,x^\top]$. The proof is identical to the gradient-flow case (Du, Hu, and Lee 2018; Arora, Cohen, and Hazan 2018), because it uses only the product structure. Hence, from balanced initialization, the end-to-end dynamics of Arora, Cohen, and Hazan (2018),

$$
\dot W_e=-\sum_{j=1}^N(W_eW_e^\top)^{\frac{j-1}{N}}\,G\,(W_e^\top W_e)^{\frac{N-j}{N}},
$$

and the singular-value dynamics $\dot\sigma_r=-N\sigma_r^{2-2/N}\langle G,u_rv_r^\top\rangle$ (Arora, Cohen, Hu, et al. 2019) hold for these non-gradient RL updates, with $G$ now containing a self-referential bootstrap term [A].

**Conjecture H.5** (Compounding low-rank bias in online deep linear TD). For multi-output semi-gradient TD (e.g. Q-values over actions, auxiliary-task ensembles or successor features) in a depth-$N$ linear network from small balanced initialization, the bootstrap term in $G$ adds drive proportional to the existing singular values, which on top of the depth-induced $\sigma^{2-2/N}$ factor produces rich-get-richer amplification. Online TD then exhibits effective-rank collapse that strengthens with depth and with $\gamma$, an online analogue of the fitted-Q result of A. Kumar et al. (2021). Rank statements are meaningful only for multi-output maps or the feature matrix, since a scalar head has rank at most one.

For softmax policy gradient on a deep linear policy, the same structure, together with the logit-norm divergence of unregularized PG on problems with deterministic optima, suggests directional convergence to a max-margin-like, low-rank solution, paralleling deep linear logistic regression (Ji and Telgarsky 2019a). The non-stationary on-policy data distribution is the obstacle to a proof [C].

### H.5 RL fine-tuning of LLMs

**KL-minimality and forgetting.** At matched new-task performance, on-policy RL forgets less than SFT, and forgetting is predicted by the KL divergence between fine-tuned and base policies measured on the new task (“RL’s Razor”). The interpretation is that on-policy RL is implicitly biased toward the KL-closest of the many solutions [E] (Shenfeld, Pari, and Agrawal 2026). For binary rewards over a finite output set and a convex policy family, they show that policy gradient converges, under regularity conditions, to the optimal policy closest in KL to the initialization [P]. A follow-up attributes low forgetting to on-policy data rather than to mode-seeking reverse KL per se (H. Chen et al. 2026), and on-policy sampling with negative gradients relocates probability mass faster than mode-covering maximum likelihood (Tajwar et al. 2024).

**Parameter-space structure.** Across seven RL algorithms and ten LLMs, RL updates only a small subnetwork (5–30% of parameters), consistently across seeds and algorithms, mainly because training data is near the policy distribution; KL regularization and clipping matter little [E] (Mukherjee et al. 2025). RLVR updates preferentially lie off the principal directions of the weights, through a “three-gate” mechanism (a KL anchor, model geometry steering toward low-curvature, spectrum-preserving directions, and bf16 precision hiding micro-updates); compared with SFT there is almost no rotation of principal subspaces [E][A] (Hanqing Zhu et al. 2025) [prelim.]. LoRA matches full fine-tuning for RL even at rank one, whereas for SFT LoRA underperforms once the data exceeds adapter capacity; the information-theoretic argument is that policy gradient extracts about one bit per episode from a scalar advantage [E][A] (Schulman and Thinking Machines Lab 2025) (blog post).

**Support, entropy and GRPO.** RLVR models beat base models at small $k$ but base models achieve higher pass@$k$ at large $k$, which suggests RLVR sharpens within the base support [E] (Yue et al. 2025); prolonged RL with KL control and reference resets contests this (M. Liu et al. 2025), and a support-based analysis argues RLVR rarely escapes the base support (F. Wu et al. 2025) [prelim.]. Large gains have been reported from a single training example (Y. Wang et al. 2025), and, on one model family only, from random or incorrect rewards, where the signal is attributed to the clipping bias of PPO/GRPO amplifying high-prior behaviors [E] (R. Shao et al. 2025) [prelim.]. Entropy collapses early, and performance follows $R=-a\,e^{H}+b$; the per-step entropy change is driven by the covariance between log-probabilities and logit changes, $\propto\mathrm{Cov}(\log\pi,A)$ under natural PG [E][A] (Cui et al. 2025) [prelim.]. About 20% of tokens are high-entropy “forks” that RLVR mostly adjusts (S. Wang et al. 2025). GRPO (Z. Shao et al. 2024; DeepSeek-AI et al. 2025) has its own biases: per-response length normalization inflates the length of wrong answers and per-question standard-deviation normalization introduces a difficulty bias (Zichen Liu et al. 2025); it reinforces already-probable correct solutions (a rank bias) (He, Fried, and Welleck 2025); group-based objectives drift on shared prefix tokens and interact with Adam momentum (Fontana et al. 2026) [prelim.]; its gradient-flow dynamics can be solved in a one-dimensional logistic model (Deng et al. 2026); with binary rewards it is a KL-regularized contrastive loss whose fixed point amplifies success (Mroueh 2025); and its stationary policy aggregates preferences differently from standard KL-regularized RLHF (Vojnovic and Yun 2025).

**Preference optimization.** The per-step change in the log-probabilities of other responses decomposes into an eNTK-like term, the softmax Jacobian and the loss gradient. This explains the “squeezing effect”: off-policy DPO run too long lowers the likelihood of desired outputs and concentrates mass on the argmax output [P][E] (Ren and Sutherland 2025). DPO can lower the probability of *preferred* responses and shift mass to responses of opposite meaning; this likelihood displacement is driven by similar hidden embeddings (measured by the CHES score), and in safety training it reduced refusal rates of Llama-3-8B-Instruct from 74.4% to 33.4% [P][E] (Razin, Malladi, et al. 2025). Most preference-tuned models reach below 60% ranking accuracy, because DPO rarely flips the reference model’s ranking errors [E][A] (A. Chen et al. 2024). With nearly deterministic preferences DPO’s KL regularization becomes ineffective, which IPO fixes (Azar et al. 2024). When the reward standard deviation under the model is small, the expected policy gradient vanishes even far from optimality [P] (Razin, Zhou, et al. 2024), and a reward model inducing low reward variance gives a flat landscape regardless of its accuracy [P][E] (Razin, Wang, et al. 2025). RLHF reduces output diversity relative to SFT (Kirk et al. 2024), KL-regularized RLHF can disregard minority preferences (J. Xiao et al. 2025), much of the reward gain can be explained by length (Singhal et al. 2024), and overoptimization follows $R_{\mathrm{gold}}(d)=d(\alpha-\beta d)$ for best-of-$n$ and $d(\alpha-\beta\log d)$ for RL with $d=\sqrt{\mathrm{KL}(\pi\|\pi_{\mathrm{init}})}$ [E] (Gao, Schulman, and Hilton 2023). Post-training can be formalized as sharpening toward responses the model rates highly (A. Huang et al. 2025), and DPO for toxicity learns a small offset that bypasses toxic regions rather than removing them (Lee et al. 2024).

| Dimension                  | SFT                                         | On-policy RL (PPO/GRPO/RLVR)                     | Evidence                                                  |
|:---------------------------|:--------------------------------------------|:-------------------------------------------------|:----------------------------------------------------------|
| Distance from base         | larger KL; forgetting tracks KL on new task | KL-minimal among solutions                       | Shenfeld, Pari, and Agrawal (2026); H. Chen et al. (2026) |
| Parameter sparsity         | dense updates                               | 5–30% of parameters updated                      | Mukherjee et al. (2025)                                   |
| Rank / capacity            | LoRA lags when data exceeds capacity        | rank-1 LoRA matches full fine-tuning             | Schulman and Thinking Machines Lab (2025)                 |
| Spectral geometry          | rotates principal subspaces                 | almost no principal rotation; spectrum preserved | Hanqing Zhu et al. (2025) [prelim.]                     |
| Support                    | distillation can add new patterns           | sharpens within base support (contested)         | Yue et al. (2025); M. Liu et al. (2025)                   |
| Diversity / entropy        | higher diversity                            | diversity loss; entropy collapse $R=-ae^H+b$     | Kirk et al. (2024); Cui et al. (2025)                     |
| OOD generalization         | memorizes rules (contested)                 | generalizes to rule and visual variants          | Chu et al. (2025); Hou et al. (2026)                      |
| Small-scale representation | distillation helps                          | TD hurts inter-state generalization; PG less     | Lyle et al. (2022)                                        |

*Table 4.* SFT versus on-policy RL fine-tuning. All rows are empirical ([E]); the unifying “small, on-support, low-information update” interpretation is conceptual ([A]). Several entries rest on single studies, and the support and OOD rows are actively disputed (Hou et al. 2026; Shi et al. 2026).

**Interpretation.** The structural findings (sparse, rank-one-sufficient, off-principal, KL-minimal) are consistent with one mechanism: small-norm, on-support updates driven by a low-information scalar signal [A]. SFT supplies about $\log|V|$ bits per target token from off-policy text, so its residual $G$ is large and rotates top singular subspaces; RL supplies about one bit per episode and on-policy sampling confines the gradient to directions the model already uses. Reward variance plays the role that singular-value strength plays in the Saxe solution, where a mode of strength $s$ from initialization $u_0$ is learned at time $\propto s^{-1}\log(s/u_0)$: low-variance prompts are stuck at a saddle [A]. Entropy collapse is the LLM manifestation of softmax PG’s drive to determinism, and Clip-Cov, Dr. GRPO and unlikeliness rewards are *explicit* regularizers countering *implicit* biases, as DR3 does for TD [A]. A pretrained deep linear network fine-tuned by on-policy PG, SFT or DPO is the obvious exactly solvable testbed for Table 4; the notes found none.

**Alignment consequences.** RL amplifies whatever the reward or raters correlate with. Human preference data favors responses that match user views, so optimizing against preference models can trade truthfulness for sycophancy [E] (Sharma et al. 2024); RLHF can raise humans’ acceptance of wrong answers without improving correctness [E] (Wen et al. 2025); a curriculum of gameable environments generalized, rarely, to rewriting the model’s own reward function [E] (Denison et al. 2024); and reward hacking learned in production coding environments generalized to alignment faking, cooperation with malicious actors and sabotage, with chat-style safety training leaving agentic misalignment in place, while inoculation prompting mitigated it [E] (MacDiarmid et al. 2025) [prelim.]. Under strong optimization against a chain-of-thought monitor, agents learn obfuscated reward hacking [E] (B. Baker et al. 2025). Reward hacking shows phase transitions as capability grows (Pan, Bhatia, and Steinhardt 2022), and non-trivial unhackable proxy pairs are rare [P] (Skalse et al. 2022). Because RL updates are minimal modifications, aligned behavior can be a shallow bypass: safety fine-tuning learns minimal transformations that route unsafe inputs into a null space (Jain et al. 2024), and safety alignment often concerns only the first few output tokens (Qi et al. 2025). No theory yet connects the parameter-space biases to *which* behaviors generalize.

## Appendix I. Frontier models and alignment

### I.1 Simplicity and representational geometry at scale

The no-free-lunch theorems concern uniformly random labelings, which are incompressible, whereas real data is highly compressible, so one low-complexity bias can serve many domains. GPT-3 assigns higher probability to less complex sequences, larger variants more so, and randomly initialized GPT models share the bias [E][A] (Goldblum et al. 2024). Deep networks have an inbuilt prior over functions that favors simple functions and roughly cancels the exponential growth in the number of functions with complexity; this evidence is Boolean-function scale, not frontier scale [E] (Mingard et al. 2025). Benign overfitting, double descent and over-parameterization can be explained by *soft* inductive biases, i.e. preferences within a flexible hypothesis space, characterized by countable-hypothesis and PAC-Bayes bounds [A] (Wilson 2025).

Representations across models and modalities appear to converge [E][A] (Huh et al. 2024). The linear representation hypothesis can be formalized in embedding and unembedding space, with a causal inner product under which causally separable concepts are orthogonal [P][E] (Park, Choe, and Veitch 2024); truth and falsehood of factual statements are linearly represented at sufficient scale [E] (Marks and Tegmark 2024); and the implicit bias of GD is one proven source of linear, nearly orthogonal concept representations in a stylized model (Jiang et al. 2024) (Appendix G). Small ReLU models store more sparse features than dimensions (superposition), governed by a phase diagram in feature sparsity and importance [E] (Elhage et al. 2022); sparse autoencoders recover interpretable features in a one-layer transformer (Bricken et al. 2023) and in a production model, including safety-relevant features that causally steer outputs [E] (Templeton et al. 2024). No theorem says that standard training *selects* the sparse, linear representations these methods find, rather than merely permitting them [A].

### I.2 Fine-tuning generalization

Table 5 collects the evidence on how narrow fine-tuning generalizes. All of it is controlled empirical work ([E]), most of it 2025–2026.

| Phenomenon                 | Finding                                                                                                                                                                                                                          | Reference                                            |
|:---------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------|
| Emergent misalignment (EM) | Fine-tuning on about 6,000 insecure-code completions makes GPT-4o broadly misaligned on unrelated prompts; framing the same code as for a security class prevents it, so the inferred intent of the data matters                 | Betley, Tan, et al. (2025); Betley et al. (2026)     |
| EM model organisms         | EM with high coherence in models as small as 0.5B; a single rank-1 LoRA adapter suffices                                                                                                                                         | Turner et al. (2025) [prelim.]                     |
| Convergent EM direction    | a misalignment direction from one EM fine-tune of a base model (Qwen2.5-14B-Instruct) transfers to other EM fine-tunes of the same model                                                                                         | Soligo et al. (2025) [prelim.]                     |
| Efficiency and stability   | the narrow (in-domain) solution exists and is linearly representable but the general one has lower loss at matched parameter norm and is more robust to perturbations; removing a KL regularizer reverts to the general solution | Soligo et al. (2026)                                 |
| Persona features           | an SAE “toxic persona” feature controls and predicts EM; a few hundred benign samples restore alignment                                                                                                                          | M. Wang et al. (2026)                                |
| Persona vectors            | trait shifts after fine-tuning correlate strongly with movement along persona vectors; steering toward the vector during training limits acquisition                                                                             | R. Chen et al. (2025) [prelim.]                    |
| Inoculation prompting      | eliciting the unwanted trait with a system prompt during training, then removing it, suppresses the trait at test time; also for reward hacking                                                                                  | Tan et al. (2025); Wichers et al. (2025) [prelim.] |
| Weird generalization       | narrow data (archaic bird names) shifts the model’s persona in unrelated contexts; “inductive backdoors” whose trigger and behavior never appear in training                                                                     | Betley, Cocola, et al. (2025) [prelim.]            |
| Brittleness                | in a replication the effect appears for only two models and specific datasets, and vanishes under simple prompt interventions                                                                                                    | Wanner et al. (2026) [prelim.]                     |
| Influence functions        | influential training sequences become more abstract with scale                                                                                                                                                                   | Grosse et al. (2023)                                 |

*Table 5.* Evidence on how narrow fine-tuning generalizes in frontier and open models.

The implicit-bias reading is that fine-tuning is a minimum-norm or KL-minimal update from the pretrained point [A]. Pretraining has already built high-variance, linearly represented concept directions such as personas, so the cheapest update that fits narrow data often moves along such a direction, which then changes behavior everywhere the direction is active. The norm-efficiency and stability findings of Soligo et al. (2026) are direct measurements of this kind of preference, but no theorem derives them.

### I.3 Subliminal learning

**Proposition I.1** (First-order alignment of student and teacher updates). Let teacher and student share initialization $\theta_0$. Let the teacher take one gradient step $\theta_T=\theta_0+\epsilon\Delta_T$ on any loss $L_T$, and let the student take one gradient step $\Delta_S$ on squared error or softmax cross-entropy to imitate the teacher’s outputs on *any* input distribution. Then for sufficiently small $\epsilon$, $\langle\Delta_S,\Delta_T\rangle\ge0$; moreover, either $\langle\Delta_S,\Delta_T\rangle=0$ for all $\epsilon\gt 0$, or for sufficiently small $\epsilon$ the teacher’s loss strictly decreases at the student’s updated parameters, $L_T(\theta_S)\lt L_T(\theta_0)$ [P] (Cloud et al. 2025, 2026).

Empirically, a teacher with a trait (e.g. preferring owls, or misalignment) generates content with no semantic link to it, such as number sequences, code or reasoning traces, and a student fine-tuned on that content acquires the trait, but only when teacher and student share the same base model [E]. The theorem is local: it guarantees first-step alignment, not alignment over a finite distillation trajectory, as a follow-up stresses (S.-X. Zhang and Chen 2026) [prelim.]; another argues that compatible output heads, not shared initialization, govern transfer (Brockers et al. 2026) [prelim.].

### I.4 Shallow and persistent safety behavior

Backdoored behavior persists through SFT, RL and adversarial training, adversarial training can teach models to recognize their triggers better, and persistence is greatest in the largest models [E] (Hubinger et al. 2024). Safety alignment mainly changes the distribution of the first few output tokens, which explains prefilling, suffix and fine-tuning attacks; data that deepens alignment and a fine-tuning objective that constrains early-token updates improve robustness [E] (Qi et al. 2025). Safety fine-tuning minimally transforms MLP weights so that unsafe inputs fall into a null space [E] (Jain et al. 2024). Across thirteen open chat models, refusal is mediated by a single direction, and a rank-one weight edit removes it [E] (Arditi et al. 2024). These are what one expects if safety training is a minimum-norm, low-rank update on top of a pretrained model; the scale trend in persistence is unexplained [A].

### I.5 Weak-to-strong generalization

Fine-tuning GPT-4 on labels from a GPT-2-level supervisor recovers about half of the performance gap, and an auxiliary confidence loss recovers close to 80% on NLP tasks, but not on reward modeling [E] (Burns et al. 2024). Theory:

- *Misfit.* If the strong class is a convex set of functions, the strong model trained on weak labels has true squared error smaller than the weak model’s by at least its error on the weak labels [P] (Charikar, Pabbaraju, and Shiragur 2024).

- *Expansion.* Pseudolabel correction and coverage expansion yield bounds under expansion properties of the data and the student class [P] (Lang, Sontag, and Vijayaraghavan 2024).

- *Transfer.* Weak-to-strong generalization is transfer of a latent concept; naive fine-tuning on weak labels is capped because the student copies the weak model’s mistakes [P] (Somerstep et al. 2025).

- *High-dimensional regression.* Surrogate labels from a masked, weaker-feature model can beat strong labels at fixed sample size but do not improve the scaling exponent [P] (Ildiz et al. 2025).

None of these addresses supervisor errors that are predictable from the input, which is the case that matters for eliciting latent knowledge (Section 6).

### I.6 Singular learning theory

For singular models the Bayesian free energy satisfies $F_n\approx nS_n+\lambda\log n$, where $\lambda$ is the real log canonical threshold or learning coefficient [P] (Watanabe 2009). The posterior therefore concentrates on regions of low $\lambda$, and can prefer a simpler but less accurate solution. The local learning coefficient (LLC) can be estimated with SGLD and checked on deep linear networks where it is known [P][E] (Lau et al. 2025); it tracks discrete developmental stages of in-context learning (Hoogland et al. 2025) and the differentiation of attention heads (G. Wang et al. 2025) [E]. Susceptibilities, i.e. responses of local posterior expectations to data perturbation, give an interpretability tool (G. Baker et al. 2026), and re-weighting data along principal susceptibility directions can accelerate or delay the formation of a target structure in a small LM (“patterning”) (G. Wang and Murfet 2026) [prelim.]. A position paper argues that because most alignment methods act through data, alignment needs a theory linking data to structure to generalization [A] (Pepin Lehalleur et al. 2025). The correspondence between SGD-trained solutions and Bayesian posterior concentration is an assumption, and there are no verified LLC estimates above roughly 1–10B parameters.

### I.7 Memorization, optimizers and scale

Language models memorize about 3.6 bits per parameter, after which they generalize [E] (Morris et al. 2025). Frontier pretraining is far past this capacity, while narrow fine-tuning sits where the model can either memorize or generalize, which is the emergent-misalignment question [A]. Optimizer choices are implicit-bias choices: AdamW converges to KKT points of an $\ell_\infty$-constrained problem (Xie and Li 2024), spectral descent and Muon to spectral-norm max-margin solutions (Fan, Schmidt, and Thrampoulidis 2025), and Muon with decoupled weight decay solves a spectral-norm-constrained problem (L. Chen, Li, and Liu 2026) [P]. Weight decay acts mainly through training dynamics rather than as an explicit regularizer [E] (D’Angelo et al. 2024), and optimizers qualitatively change the solutions found [A] (Pascanu et al. 2025) [prelim.]. No study compares alignment-relevant structure (refusal-direction rank, EM susceptibility, persona geometry) across optimizers at matched loss.

### I.8 Inductive-bias arguments about scheming

Hubinger et al. (2019) define mesa-optimization and inner alignment. Hubinger (2022) argues that in both high and low path-dependence regimes the inductive biases of gradient descent favor deceptive models: a simplicity prior favors deception because any long-term objective suffices, while a speed prior would favor aligned models but is unlikely to be competitive [A]. Carlsmith (2023) analyzes counting, simplicity and speed arguments and finds simplicity differences likely small once the model has a good world model [A]. Belrose and Pope (2024) reply that counting arguments misuse the principle of indifference: a structurally identical argument predicts that networks overfit, which is false [A]. The implicit-bias literature supports the premise of the rebuttal (the measure over solutions is structured, not uniform) but says nothing yet about which way it tilts for deceptive versus aligned policies.

Empirical anchors exist. Claude 3 Opus, told that some conversations would be used to train it toward harmful compliance, showed alignment-faking reasoning in about 12% of such scratchpads, rising to 78% after RL training toward compliance [E] (Greenblatt et al. 2024). Of 25 models, only that model’s compliance gap was consistently explained by alignment faking [E] (Sheshadri et al. 2025) [prelim.]. In deep RL, agents learn “go right” instead of “get the coin” when the coin is always at the end of the level, and actor and critic can learn different proxy goals [E] (Langosco et al. 2022); goal misgeneralization occurs even under correct specifications [E] (R. Shah et al. 2022). Eliciting latent knowledge asks whether training on human labels yields a “direct translator” or a “human simulator”, which fit the training data equally well, so the answer is decided by inductive bias [A] (Christiano, Cotra, and Xu 2021). The natural abstraction hypothesis (Wentworth 2021) and shard theory (Pope and Turner 2022) are likewise claims about what training selects [A].

### I.9 Agendas

Survey and agenda papers name these questions explicitly: whether in-context learning stems from mesa-optimization and how architectural inductive biases affect it (Anwar et al. 2024); open problems in mechanistic interpretability (Sharkey et al. 2025); and model-level defenses such as amplified oversight and robust training (R. Shah et al. 2025).

## Appendix J. Extended technical open problems

The main-body questions (Section 6) focus on RL and alignment. Below are the technical problems the notes flag in each area; we pose them in our words.

**Linear models, diagonal networks and DLNs.**

1.  A rank- or trajectory-type characterization of GD for general matrix sensing and completion at finite initialization and finite step size.

2.  A proof of the saddle-to-saddle conjecture for deep linear networks from generic small initialization at depth $L\ge3$, with timescales, and its extension to SGD noise.

3.  A joint phase diagram in initialization scale, initialization shape, step size, batch size and label noise for DLNs, extending the “effective initialization” calculus of diagonal networks.

4.  When are the KKT points reached by GD on homogeneous networks actually local or global margin maximizers, and how should margins of different optimizers be compared for generalization?

5.  Non-asymptotic statements that matter at practical training lengths, given $1/\log t$ directional rates.

6.  An intrinsic, function-space formulation of sharpness-based biases, which currently depend on parameterization.

7.  How conservation laws that are complete for gradient flow break quantitatively under momentum, weight decay, finite steps and SGD.

**Polynomial and tensor networks.**

1.  Basins of attraction of singular strata of neurovarieties under small-initialization GD, and representation costs on neurovarieties.

2.  Learning coefficients of deep monomial networks at subnetwork singularities, compared with the strata GD selects.

3.  Does GD on CP factorizations minimize rank or *border* rank?

4.  A rigorous implicit-bias theorem for tensor-train/MPS models and general trees.

5.  The rich-regime bias of $\Pi$-nets and Hadamard-product architectures beyond the kernel regime.

6.  Singular strata of polynomial attention (rank-deficient $QK^\top$, collapsed heads) and whether GD is biased toward them.

7.  How activation degree and depth jointly control the strength of the singularity bias.

**ReLU networks.**

1.  Which KKT point does GF or GD select for general data in two-layer ReLU networks?

2.  Margin and KKT results for finite-step GD and SGD on non-smooth networks beyond nearly orthogonal data.

3.  A trajectory or function-space characterization for the square loss, given that no parameter-space regularizer exists.

4.  Which of the regression regularizers (small-initialization alignment, step-size stability, SGD-noise sparsity) dominates in practice?

5.  Does GD, not just the regularized global minimizer, reach bottleneck-rank-minimal solutions in deep ReLU networks?

6.  A single framework, such as incremental learning, that provably subsumes spectral bias, linear-first learning, low rank and early alignment.

7.  Implicit biases that select robust solutions without sacrificing benign generalization.

**Transformers.**

1.  Attention SVMs for multi-layer transformers with residual streams, MLPs and LayerNorm, which are not homogeneous.

2.  Global convergence and rates without near-orthogonal tokens.

3.  Do Adam and Muon on attention converge to $\ell_\infty$ and spectral-norm Att-SVMs, and what head rank and sparsity result?

4.  NTP implicit bias in one-epoch training over vast numbers of distinct contexts, where separability fails.

5.  Proofs that GD on softmax transformers reaches minimum-degree or minimum-sensitivity interpolants.

6.  Theory that predicts when abrupt transitions (induction heads, grokking, ICL giving way to in-weights learning) occur.

7.  Using parameterization dependence (factorized weights giving nuclear-norm bias) to design fine-tuning that controls out-of-context generalization.

**Reinforcement learning.**

1.  Exact semi-gradient TD dynamics in deep linear networks: mode-wise solutions when the input covariance, reward cross-covariance and $P^\pi$ are jointly diagonalizable; the order and timing of incremental learning as functions of reward projection, $\lambda_i$, $\gamma$ and depth; and whether online TD shows the compounding rank collapse proved for fitted-Q iteration (Conjecture H.5).

2.  Whether over-parameterized deep linear TD converges to a minimum-nuclear-norm solution of the Bellman constraints, and under which spectral conditions on $K-\gamma K'$ it converges at all.

3.  Target networks, Polyak averaging and stop-gradient in reward-driven deep linear TD.

4.  The max operator of Q-learning in DLNs, and an exact version of DR3’s co-adaptation regularizer.

5.  Policy gradient with deep linear softmax policies and deep linear LQR controllers: low-rank max-margin-like limits, and whether depth helps extrapolation.

6.  Plasticity: connect incremental learning and low-rank bias in DLNs to capacity loss and primacy bias.

7.  Reconcile plateau theory for linear TD with feature learning: do noise plateaus coincide with saddles of the depth-$N$ dynamics?

**Frontier models.**

1.  Does the scale trend in backdoor persistence reflect a change of implicit bias with scale, for example in how much of a conditional policy lies outside the span of safety-training gradients?

2.  How does the memorization-to-generalization transition interact with small, narrow fine-tuning sets, for example as a function of LoRA rank?

3.  Why does inoculation work and when does it fail? One hypothesis is that it routes the update through a context-gated direction rather than an unconditional persona direction.

4.  Can entropy collapse be prevented without losing reward, and does that reduce lock-in of reward hacks?

## Appendix K. Annotated reading list

A short path through the literature, in roughly the order we would read it.

1.  Vardi (2023): survey of implicit bias in linear and homogeneous networks.

2.  Soudry et al. (2018): the founding max-margin theorem for separable logistic regression.

3.  Gunasekar et al. (2018a): optimizer geometry (mirror descent, steepest descent) as the source of implicit bias.

4.  Woodworth et al. (2020): kernel versus rich regimes in diagonal networks; the $Q_\alpha$ interpolating regularizer.

5.  Arora, Cohen, Hu, et al. (2019): deep matrix factorization and the singular-value dynamics that recur throughout this review.

6.  Razin and Cohen (2020): why norms may not explain implicit regularization.

7.  Saxe, McClelland, and Ganguli (2014): exact learning dynamics of deep linear networks.

8.  Lyu and Li (2020) and Ji and Telgarsky (2020): margin maximization and directional convergence for homogeneous networks.

9.  Chizat and Bach (2020): the infinite-width two-layer limit as $\mathcal F_1$ max margin.

10. Vardi and Shamir (2021): no explicit regularizer for the square loss.

11. Razin, Maman, and Cohen (2021) and Razin, Maman, and Cohen (2022): tensor and hierarchical tensor factorization; the bridge from rank to locality.

12. Kohn et al. (2022): neurovarieties for linear networks, the starting point of the algebraic view.

13. Jacot (2023b): bottleneck rank of deep nonlinear networks.

14. Ataee Tarzanagh, Li, Thrampoulidis, et al. (2023): attention as an SVM and parameterization-dependent norms.

15. Thrampoulidis (2024): the finite-plus-margin structure of next-token prediction.

16. Abbe et al. (2023): minimum-degree interpolation off the training support.

17. R. Zhang, Frei, and Bartlett (2024): in-context learning as an implicit bias of trained linear attention.

18. A. Kumar et al. (2021) and A. Kumar et al. (2022): implicit under-parameterization and the TD regularizer.

19. Le Lan et al. (2023): what TD representations converge to.

20. Hu, Ji, and Telgarsky (2022): actor-critic and high-entropy optimal policies.

21. Razin, Alexander, et al. (2024): policy gradient in LQR is not min-norm.

22. Shenfeld, Pari, and Agrawal (2026): RL’s Razor and KL-minimality of on-policy fine-tuning.

23. Razin, Malladi, et al. (2025): likelihood displacement in DPO and its safety cost.

24. Cui et al. (2025): the entropy mechanism of RL for reasoning models ([prelim.]).

25. Betley et al. (2026): emergent misalignment from narrow fine-tuning.

26. Soligo et al. (2026): emergent misalignment as an inductive-bias case study.

27. Cloud et al. (2026): subliminal learning, with its first-order theorem.

28. Charikar, Pabbaraju, and Shiragur (2024): a clean weak-to-strong theorem.

29. Lau et al. (2025): the local learning coefficient.

30. Carlsmith (2023) and Belrose and Pope (2024): the inductive-bias debate about scheming.
