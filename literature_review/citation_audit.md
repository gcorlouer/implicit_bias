# Citation audit of the implicit-bias literature review

Audit of `implicit_bias_review.tex` and `references.bib` (December 2026), carried out before the review was committed. It covers the bibliographic data of every entry in `references.bib` and the cited claims in the main body (Sections 1 to 6, including Table 1) and in every formal statement of the appendix, with a spot check of appendix prose that rested on entries the research notes had flagged.

## Method

**Bibliographic data.**

- **Parsing.** `references.bib` was parsed by a script and every entry compared field by field with external metadata.
- **arXiv.** The 340 entries with an arXiv identifier were fetched from the arXiv API (`export.arxiv.org`, batches of at most 50 identifiers, at least 3 s between requests). For each one we compared the title, every author (order and spelling, with accents and LaTeX escapes normalized), and the arXiv comment and journal-reference fields, which often state the published venue. All 340 identifiers exist and none is withdrawn. This includes all 17 identifiers of the form 26xx.xxxxx.
- **Semantic Scholar.** The same 340 identifiers were looked up through the Semantic Scholar batch endpoint (`POST /graph/v1/paper/batch`); all 340 were found. Venue, year, pages, DOI and DBLP key were compared with the bib entry, and every disagreement was resolved individually. Eight further records were fetched by arXiv identifier or DOI. Entries without an arXiv identifier were looked up with the title-match endpoint (`/graph/v1/paper/search/match`), spaced 60 s apart because of rate limiting.
- **DBLP.** DBLP could not be queried: `dblp.org` answered every API request with a proof-of-work bot challenge (HTTP 202). DBLP keys reported by Semantic Scholar (for example `conf/nips/...`) were used instead.
- **Published versions.** Where a published version exists it is cited, and the arXiv identifier is kept in `eprint`/`note`.
- **Verification fields.** After the checks, the `verification` and `verification_note` fields were removed from all entries: 133 had been marked `unverified` and 98 `partial`.

**Claims.**

- **Scope.** A script listed every `\cite` in the main body (140 keys) and in the theorem, proposition, conjecture, definition and remark environments of the appendix (28 keys, 7 of which are cited only there).
- **What was compared.** Each claim was checked against the arXiv abstract. Where the claim quotes a formula, number or theorem statement, it was also checked against the full text, which we downloaded as PDF and converted with `pdftotext`. Rigor labels were compared with what each paper proves or measures, and the "preliminary" label with each work's publication status.
- **Full texts read.** These include Razin et al. 2021 (CP dynamics), Thrampoulidis 2024 (NTP), Zhang, Frei and Bartlett 2024 (linear self-attention), Ahn et al. 2023, Woodworth et al. 2020, Arora et al. 2018 and 2019, Gunasekar et al. 2018, Barrett and Dherin 2021, Smith et al. 2021, Wang et al. 2021, Li et al. 2024, Kumar et al. 2021 and 2022, Shahverdi et al. 2025 and 2026, Razin et al. 2022 and 2025, Cloud et al. 2025, Zhang et al. 2026 (quantum subliminal learning), Shenfeld et al. 2026, Greenblatt et al. 2024, Soligo et al. 2025 and 2026, Burns et al. 2024, Julistiono et al. 2026 and Vasudeva et al. 2025.
- **Appendix spot check.** We searched the appendix for every hedge that pointed back to the notes ("statement as recalled", "notes' reconstruction", "unverified in the notes", "per the notes", and similar). Each such claim was checked against the source and then either confirmed and the hedge removed, or reworded. We also checked the context of every appendix-only citation to a formerly `unverified` entry against its abstract.

**Build.** We rebuilt with `latexmk -pdf`: no undefined citations or references, no overfull boxes and no BibTeX warnings. The main body runs from p. 3 (`\label{sec:intro}`) to p. 7 (`\label{endofmain}`), i.e. 5 pages; the PDF has 57 pages in total, as before.

## Counts

| Item | Count |
|---|---|
| Bib entries checked | 357 (all cited; no uncited or missing keys) |
| with arXiv identifier, checked against the arXiv API | 340 (+2 identifiers added: `he2025rewarding`, `templeton2024scaling`) |
| found in Semantic Scholar by arXiv identifier | 340 / 340 |
| Entries with corrected bibliographic errors (authors, title, venue, year, identifier) | 16 |
| Entries completed with missing pages, volume, number, DOI or arXiv identifier | 11 |
| Entries whose `journal` field was split into `journal`/`volume`/`number`/`pages` (formatting only) | 22 (8 of them also among the 27 above) |
| Entries removed | 0 |
| Entries kept although not confirmable through the APIs | 8 (see "Residual caveats") |
| `verification`/`verification_note` fields removed | 231 entries |
| Main-body citation keys checked | 140 |
| Formal-statement citation keys checked | 28 |
| Claim rewordings and label corrections in the .tex | 19 in the main body, 32 in the appendix (one table row each, below) |

## Bibliographic corrections

| Key | Field | Old | New | Evidence |
|---|---|---|---|---|
| julistiono2026optimizing | author | `{Kristanto Julistiono}, Addison` | `Julistiono, Addison Kristanto` | arXiv author "Addison Kristanto Julistiono"; surname Julistiono |
| julistiono2026optimizing | journal | `Journal of Machine Learning Research, 27` | `Journal of Machine Learning Research`, volume 27 | arXiv comment "Published at JMLR" |
| shi2026why | author | `Genabith, Josef van` | `{van Genabith}, Josef` | arXiv metadata; compound surname |
| wanner2026weird | author | `Durme, Benjamin Van` | `{Van Durme}, Benjamin` | arXiv metadata; compound surname |
| lyle2023understanding | author | `Pires, Bernardo Avila` | `{{\'A}vila Pires}, Bernardo` | compound surname, as already in `tang2023understanding` |
| cloud2026language | author | `Cloud, Alex and Le, Minh and Chua, James and others` | full list of 9 authors (Cloud, Le, Chua, Betley, Sztyber-Betley, Mindermann, Hilton, Marks, Evans) | Semantic Scholar record of the Nature article |
| cloud2026language | journal | `Nature, 652:615--621` | `Nature`, volume 652, pages 615--621, DOI 10.1038/s41586-026-10319-8 | Semantic Scholar |
| qian2019implicit | booktitle | ICML | NeurIPS (2019) | Semantic Scholar venue |
| milanesi2021implicit | type/venue | `@article`, arXiv preprint | `@inproceedings`, IJCNN 2021, pp. 1--8, DOI 10.1109/IJCNN52387.2021.9533690 | Semantic Scholar |
| mixon2020neural | journal/year | arXiv preprint, 2020 | Sampling Theory, Signal Processing, and Data Analysis, vol. 20, 2022, DOI 10.1007/s43670-022-00027-5 | Semantic Scholar |
| xiao2024algorithmic | journal/year | arXiv preprint, 2024 | Journal of the American Statistical Association, vol. 120, pp. 2154--2164, 2025, DOI 10.1080/01621459.2025.2555067 | arXiv comment; Semantic Scholar |
| wang2025reinforcement | type/venue | `@article`, arXiv preprint | `@inproceedings`, NeurIPS 2025 | Semantic Scholar (DBLP `conf/nips/WangYZRLPCHWGCW25`) |
| wang2025beyond | type/venue | `@article`, arXiv preprint | `@inproceedings`, NeurIPS 2025 | arXiv comment "Accepted to NeurIPS 2025" |
| chen2025muon | journal/year | arXiv preprint, 2025 | Transactions on Machine Learning Research, 2026 | Semantic Scholar |
| hoogland2024loss | journal | `Transactions on Machine Learning Research (to appear)` | `Transactions on Machine Learning Research` | Semantic Scholar (DBLP `journals/tmlr/HooglandWFCWM25`) |
| deepseek2025r1 | title | DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | DeepSeek-R1 Incentivizes Reasoning in LLMs through Reinforcement Learning | title of the Nature article (Semantic Scholar) |
| deepseek2025r1 | journal | arXiv preprint | Nature, vol. 645, pp. 633--638, DOI 10.1038/s41586-025-09422-z (arXiv identifier kept) | Semantic Scholar |
| he2025rewarding | eprint/pages | none | arXiv 2506.02355; EMNLP 2025 pp. 25548--25560 | arXiv metadata (authors He, Fried, Welleck confirmed); Semantic Scholar |
| galanti2025sgd | title | SGD with Weight Decay Secretly Minimizes the Ranks of Your Neural Networks | SGD and Weight Decay Secretly Minimize the Rank of Your Neural Network | arXiv (current version v7) |
| galanti2025sgd | venue/year | CPAL 2025 (`@inproceedings`) | arXiv preprint 2206.05794, 2024 (`@article`) | The CPAL publication could not be confirmed (no venue in Semantic Scholar); year of arXiv v7 |
| lyle2022learning | pages | none | 14560--14581 | Semantic Scholar title match confirms the ICML 2022 title with "Deep" (the arXiv title lacks it) |
| hariz2024implicit | pages | none | 2359--2367 | Semantic Scholar (DBLP `conf/aistats/HarizKAMA24`); author list confirmed |
| mulayoff2021implicit | pages | none | 17749--17761 | Semantic Scholar (DBLP `conf/nips/MulayoffMS21`) |
| nacson2022implicit | pages | none | 16270--16295 | Semantic Scholar (DBLP `conf/icml/NacsonRSS22`) |
| aoyagi2005stochastic | journal | `Neural Networks, 18` | `Neural Networks`, vol. 18, no. 7, pp. 924--933, DOI 10.1016/j.neunet.2005.03.014 | Semantic Scholar title match (DBLP `journals/nn/AoyagiW05`) |
| arjevani2025geometry | pages | none | 174--209 | Semantic Scholar |
| wei2023deep | pages | none | 10473--10486 | Semantic Scholar |
| parhi2022what | pages | none | 464--489 | Semantic Scholar |
| zhang2024trained | number/pages | none | no. 49, pp. 1--55 | Semantic Scholar |
| betley2026training | DOI | none | 10.1038/s41586-025-09937-5 | Semantic Scholar |
| templeton2024scaling | eprint | none | arXiv 2605.29358 (the 2024 Transformer Circuits citation is kept) | Semantic Scholar title match; arXiv API (same title; 26 authors, first author Templeton) |

Journal fields of the form `Name, vol(no):pages` were split into separate fields, without changing their content, in: vardi2023implicit, soudry2018implicit, chou2024gradient, kubjas2024geometry, finkel2025activation, kohn2022geometry, arjevani2025geometry, martin2026high, wei2023deep, aoyagi2005stochastic, levine2019quantum, parhi2021banach, parhi2022what, boursier2025early, papyan2020prevalence, xu2020frequency, julistiono2026optimizing, zhang2024trained, agarwal2021theory, mingard2025deep, betley2026training, cloud2026language.

**Checked and left unchanged.**

- **Title differences.**
  - `ji2019implicit` keeps its COLT 2019 title. The arXiv title differs, and the arXiv comment confirms the COLT title.
  - `wang2021implicit` keeps the arXiv/PMLR title ("The Implicit Bias for ...").
- **Author lists.**
  - `kalimeris2019sgd` uses the NeurIPS author order (Kalimeris, Kaplun, Nakkiran, Edelman, Yang, Barak, Zhang), which matches the DBLP key `KalimerisKNEYBZ19`; arXiv lists the authors in a different order.
  - `li2022implicit`: arXiv metadata contains the typo "JasonD."; the bib is correct.
  - Author lists with more than ten authors keep "and others".
- **Published versions not adopted.**
  - `fontana2026hidden` and `liu2025prorl` remain arXiv citations. Semantic Scholar lists a venue for them (ACL 2026 and NeurIPS 2025) but no DBLP conference record, and the arXiv metadata does not confirm the venue.
  - `cai2019neural` keeps its NeurIPS 2019 version, although a later journal version exists (Mathematics of Operations Research).
  - `agarwal2021theory` keeps its JMLR version; Semantic Scholar shows the earlier COLT version.
- **Entries without an arXiv identifier confirmed by title match.**
  - `xiao2022understanding`: ICLR 2022, all seven authors as in the bib (DBLP `conf/iclr/XiaoDMRGHS22`).
  - `aoyagi2005stochastic` and `templeton2024scaling`: see the table above.

## Claim rewordings in the main body

| Location | Old | New | Reason |
|---|---|---|---|
| §2 Linear models | "mini-batch Adam, learning-rate schedules and finite Newton--Schulz iterations change them \citep{baek2026implicit,gronich2026watch,wu2026spectral} \pre" | "per-sample Adam \citep{baek2026implicit}, learning-rate schedules and finite Newton--Schulz iterations \citep{gronich2026watch,wu2026spectral} \pre change them" | Baek et al. analyze incremental (one-sample) Adam, not mini-batch Adam, and the paper is published (ICLR 2026), so the preliminary label applies only to the other two. |
| §2 DLNs | "Saddle-to-saddle rank growth for generic initialization at depth ≥3 is conjectured" | "... from small generic initialization is conjectured" | Jacot et al. 2021 state the conjecture for vanishing initialization variance; the paper imposes no depth ≥3 condition. |
| §2 Polynomial networks | "Subnetworks form the singular locus of the neuromanifold and are argued to attract training \citep{shahverdi2026learning}; ... Polynomial CNNs lack this bias \citep{shahverdi2025geometry}." | "Subnetworks give singularities of the neuromanifold that, in MLPs but not CNNs, are often critical points of the squared loss, which is argued to make them attract training \citep{shahverdi2026learning}; ..." (CNN sentence removed) | The MLP/CNN contrast is a result of Shahverdi et al. 2026, not of the 2025 CNN paper. The 2026 paper proves that the singularities are often critical points but argues, without proof, that they attract training. |
| §2 Tensor networks | "such networks can learn data if and only if the data have low entanglement across the tree's cuts" | "locally connected networks can accurately predict data if and only if the data have low entanglement across canonical partitions" | Wording of the result of Alexander et al. 2023, which concerns prediction accuracy and canonical partitions. |
| §2 ReLU | "small-initialization early alignment, giving sparse, near-linear solutions \citep{boursier2025early}" | "... giving sparse solutions but sometimes spurious stationary points" | Boursier and Flammarion 2025 show sparsity and a failure to reach global minima; "near-linear" is not their result. |
| §2 ReLU | "of which neural collapse is a special case \citep{sukenik2024neural}" | "strongly enough that deep neural collapse is not optimal beyond two layers or classes" | Súkeník et al. 2024 show the opposite of "special case": the low-rank bias makes deep neural collapse suboptimal. |
| §2 Transformers | "sensitive functions sit at sharp minima \citep{hahn2024why}" | "transformers computing sensitive functions occupy isolated points in parameter space" | Wording of the theorem of Hahn and Rofin 2024. |
| §2 Transformers | "\citep{carroll2025dynamics} \rE" | "(\rE, \pre)" | The paper is an arXiv preprint (2025). |
| §2 Transformers | "The reversal curse \citep{zhu2024towards} and the generalization/hallucination trade-off in out-of-context reasoning \citep{huang2025generalization} are implicit-bias artifacts" | "Training dynamics explain the reversal curse \citep{zhu2024towards}, and a nuclear-norm bias of factorized attention weights explains out-of-context reasoning, the source of both generalization and hallucination \citep{huang2025generalization}" | States what each paper proves: weight asymmetry in the training dynamics for Zhu et al., and the nuclear-norm bias of factorized output-value matrices for Huang et al. |
| Table 1, RL row | "PG: max-entropy optimum" | "PG: high-entropy optimum" | Hu, Ji and Telgarsky 2022 show a preference for high-entropy optimal policies, not convergence to the maximum-entropy one. |
| §3(e) | "linear-softmax actor-critic picks the highest-entropy optimal policy" | "... prefers high-entropy optimal policies" | Same reason. |
| §3 RL fine-tuning | "entropy collapses as $R=-a\,e^H+b$" | "entropy collapses, with performance $R=-a\,e^H+b$" | In Cui et al. 2025 the law relates performance $R$ to entropy $H$; it does not describe the entropy trajectory. |
| §3 RL fine-tuning | "GRPO's normalizations and clipping add length, difficulty and prior-amplification biases \citep{liu2025understanding,shao2025spurious} \pre" | "GRPO's normalizations add length and difficulty biases \citep{liu2025understanding} and its clipping a prior-amplification bias \citep{shao2025spurious} \pre" | Liu et al. 2025 is published (COLM 2025); the preliminary label belongs to Shao et al. only. |
| §3 RL fine-tuning | "RLHF speed is governed by reward variance, not reward-model accuracy" | "Low reward variance slows RLHF however accurate the reward model is" | Razin et al. 2025 prove that low variance gives a flat landscape regardless of accuracy; they do not claim that accuracy is irrelevant. |
| §4 Fine-tuning generalization | "induced by one rank-1 LoRA \citep{turner2025model}; misalignment directions converge across models \citep{soligo2025convergent}" | "... \citep{turner2025model} \pre; a misalignment direction transfers across EM fine-tunes of one base model \citep{soligo2025convergent} \pre" | Soligo et al. 2025 study fine-tunes of a single base model (Qwen2.5-14B-Instruct), not several model families; both papers are arXiv preprints. |
| §4 Safety, oversight | "Weak-to-strong theory \citep{burns2024weak,charikar...,lang...,somerstep...} \rP assumes ..." | "Weak-to-strong generalization is empirical \citep{burns2024weak} \rE; its theory \citep{charikar...,lang...,somerstep...} \rP assumes ..." | Burns et al. 2024 is an empirical paper. |
| §4 Safety, oversight | "RL raised alignment faking from 12% to 78%" | "RL raised alignment-faking reasoning from 12% to 78%" | The 12% and 78% figures of Greenblatt et al. 2024 are rates of alignment-faking reasoning in the scratchpad (prompted helpful-only setting). |
| §4 Safety, oversight | "\citep{baker2025monitoring} \rE" | "(\rE, \pre)" | The paper is an arXiv preprint. |
| §4 Safety, oversight | "\citealp{pascanu2025optimizers})" | "\citealp{pascanu2025optimizers}, \pre)" | The paper is an arXiv preprint (2025). |

## Claim rewordings and label corrections in the appendix

| Location | Change | Reason |
|---|---|---|
| App. A, "Rigor labels" | Removed the statement that some formulas were "reconstructed in the underlying research notes" and flagged "statement as recalled"; the paragraph now says that the quoted formulas were checked against the cited papers and that hypotheses are abbreviated. | Every formula that had been flagged was checked against the source (see the rows below). |
| App. A, "Bibliography flags" → "Bibliography" | The description of the `verification` fields was replaced by a description of the arXiv and Semantic Scholar check. | The fields were removed from the bib. |
| App. B, after Theorem B.1 | "the regression limit depends on the step size and is not given by the norm (statement as recalled)" → "... depends on the step size, and even for infinitesimal steps it is not the norm's minimum-distance interpolant \citep{gunasekar2018characterizing}" | Confirmed in Gunasekar et al. 2018, Section 3. |
| App. B, extensions of Theorem B.2 | "primal--dual analyses give roughly $1/t$ rates ..., dual acceleration gives roughly $1/t^2$ (rates as recalled)" → "a primal--dual analysis gives $O(1/t)$ margin and bias rates with an aggressive step-size schedule ..., and a momentum method derived from dual acceleration gives $\tilde O(1/t^2)$ margin rates" | Confirmed from the abstracts of Ji and Telgarsky 2021 and Ji, Srebro and Telgarsky 2021. |
| App. B, adaptive optimizers | "With a non-vanishing $\epsilon$, RMSProp and Adam asymptotically behave like GD and maximize the $\ell_2$ margin (statement as recalled)" → "With a fixed $\epsilon>0$, the exponential-moving-average conditioners of RMSProp and Adam let them maximize the $\ell_2$ margin on homogeneous networks (limit directions are KKT points), whereas AdaGrad's accumulated conditioner does not" | Confirmed in Wang et al. 2021 (abstract and Section 3). |
| Table 2 | Gronich et al. 2026, status "P (details unverified)" → "P"; Baek et al. 2026, "Per-sample (mini-batch) Adam", status "prelim." → "Per-sample (incremental) Adam", status "P" | Gronich et al.: abstract checked, ICML 2026 (arXiv comment). Baek et al.: ICLR 2026, proven results for incremental Adam. |
| App. B, step size and noise | "(both statements to leading order in $\eta$; formulas as recalled)" → "over the $m$ mini-batches of an epoch, for the mean iterate under random shuffling ... (both statements to leading order in $\eta$)" | Both formulas confirmed: $\tilde E=E+\frac h4\|\nabla E\|^2$ (Barrett and Dherin 2021, Theorem 3.1) and $\tilde C_{SGD}=C+\frac{\epsilon}{4m}\sum_k\|\nabla\hat C_k\|^2$ (Smith et al. 2021, Eq. 20). |
| App. C.1 | HaoChen et al. 2021: "isotropic Gaussian noise of comparable scale does not (as recalled)" → "SGD with Gaussian noise, or GD, overfits to dense solutions with large norm \rP" | Wording of the abstract. |
| Theorem C.4 | "for linear and ReLU architectures these are all the conservation laws \citep{marcotte2023abide}" → "for a number of ReLU architectures the known laws are all the independent conservation laws" | Marcotte et al. 2023 confirm completeness for "a number of ReLU network architectures". |
| App. C.3, incremental learning | "For generic small initialization and depth ≥3, ... prove parts of it" → "For deep linear networks from vanishingly small generic initialization, ... and prove the dynamics between the first two saddles" | Wording of Jacot et al. 2021. |
| App. H.2 (Shin et al. 2026) | Removed \pre | Published at ICLR 2026 (arXiv comment). |
| App. D, singularity bias | Rewritten: singularities arise from sparse subnetworks (completely characterized for CNNs, partially for MLPs); for MLPs, not CNNs, they are proven to be often critical points of the MSE loss \rP; attraction is argued from prior work, not proved \rA. Removed "(whether attraction is proved ... could not be confirmed from the notes)". | Checked against Shahverdi et al. 2026 (abstract and Section 4). |
| App. E, two readings of TTN | "If the HT theorems hold for arbitrary trees, the caterpillar case would cover TT; we could not confirm this from the notes." → "The local-component dynamics of \citet{razin2022implicit} are stated for an arbitrary mode tree, hence also for the caterpillar tree; whether they transfer to the standard TT/MPS core parameterization ... has not been shown." | Theorem 1 of Razin et al. 2022 holds for any mode tree (their Definition 1). |
| Theorem E.1 | Title "CP component dynamics; statement as recalled" → "CP component dynamics" | Formula confirmed against Razin et al. 2021 (Theorem 1 and Corollary 1); the rank-one convergence statement matches their Theorem 2. |
| App. F.1 | Cai et al. 2025: "\pre (the notes record this entry as unverified)" → "\rP" | Published at ICML 2025; the abstract confirms the claim. |
| App. F.3 | Min et al. 2024: "(an item the notes record as unverified)" → one-sentence summary of their result (alignment-time bound, $O(1/t)$ loss, approximately low-rank first layer) \rP | Abstract checked; ICLR 2024. |
| App. F.7 | Yang and Hu 2021: "(unverified in the notes)" → added the feature-learning versus kernel dichotomy | Abstract checked; ICML 2021. |
| App. F.8 | Removed "(The notes list the three papers in this paragraph without verifying them ...)" | Frei et al. 2023, Vardi et al. 2022 and Haim et al. 2022 confirmed from their abstracts. |
| App. G.1, NTP with attention | "In the notes' reconstruction, $W_t\approx W^{fin}+\|W_t\|W^{svm}/\|W^{svm}\|$" → "The weights decompose as $W_t\approx C_tW^{svm}+W^{fin}$ with $C_t\to\infty$" | Li et al. 2024 state $W(\tau)\approx C(\tau)W^{svm}+W^{fin}$. |
| Theorem G.3 | "(e.g. $d\ge m$)" → "(e.g. $d>m$ with linearly independent $h_j$)"; removed "(setup partly reconstructed in the notes)" | Checked against Thrampoulidis 2024. |
| App. G.4, scan and snap | "then freezes ... (notes: [R])" → "then nearly freezes in a learning-rate-controlled phase transition" | Wording of the abstract of Tian et al. 2023. |
| App. G.5, ICL | "in the notes' reconstruction, $\hat y_q=x_q^\top\Gamma^{-1}\frac1N\sum_iy_ix_i$" → "on a test prompt of length $M$ ... $\frac1M\sum_{i=1}^M y_ix_i$ ..., $N$ being the training prompt length" | Checked against Zhang, Frei and Bartlett 2024: $\Gamma$ uses the training length $N$, while the average runs over the $M$ test-prompt examples. |
| App. H.2, fitted Q-iteration | "The mechanism, as the notes reconstruct it, is ... \rA" → "In their deep-linear analysis, which builds on \citet{arora2019implicit}, the low-rank bias of gradient descent within each fitting iteration is inherited by the next target ..., so the rank drop compounds across iterations." | Confirmed in Kumar et al. 2021, Section 4. |
| App. H.2, DR3 | "In the notes' recollection, the supervised regularizer is $\propto\sum_i\|\nabla Q\|^2$ and the TD regularizer adds a cross term $\propto-\gamma\sum_i\nabla Q^\top\nabla Q'$" → "With identity noise covariance, the TD regularizer is $\sum_i\|\nabla_\theta Q(s_i,a_i)\|^2-\gamma\sum_i\nabla_\theta Q(s_i,a_i)^\top\nabla_\theta Q(s'_i,a'_i)$ (stop-gradient on the second factor) ..." | Kumar et al. 2022, Eq. 4 and the simplification that follows it. |
| App. H.5, KL-minimality | "the simplified-setting theory in that paper was not checked in the notes" → statement of their theorem (binary rewards, finite output set, convex policy family: policy gradient converges to the KL-closest optimal policy) \rP | Shenfeld et al. 2026, Theorem 5.2. |
| App. H.5 (Chen et al. 2026; Deng et al. 2026) | Removed \pre | Published: ICML 2026 (arXiv journal reference) and COLM 2026 (arXiv comment). |
| App. H.5, alignment consequences | Removed "and an independent reproduction found weaker emergent misalignment from reward hacking than the original report (per the notes)" | The claim was uncited; the notes give only a LessWrong author page as its source, so it could not be verified. |
| Table 5, convergent EM direction | "a misalignment direction from one model transfers to others" → "... from one EM fine-tune of a base model (Qwen2.5-14B-Instruct) transfers to other EM fine-tunes of the same model" | Soligo et al. 2025. |
| Table 5 (Soligo et al. 2026; Wang et al. 2025) and App. K | Removed \pre | Published at ICLR 2026: arXiv comment for Soligo et al.; for Wang et al., the ICLR 2026 proceedings link in the notes (Semantic Scholar has only the arXiv record). |
| Proposition I.1 | "as stated in the notes" removed from the title; "the teacher's loss at the student's updated parameters does not increase" → "either $\langle\Delta_S,\Delta_T\rangle=0$ for all $\epsilon>0$, or for sufficiently small $\epsilon$ the teacher's loss strictly decreases at the student's updated parameters, $L_T(\theta_S)<L_T(\theta_0)$" | Cloud et al. 2025, Lemma 1 and Theorem 1. |
| App. I.3 | Removed "Both follow-ups are recorded in the notes only from search summaries." | Zhang et al. 2026 (Section S3, "local-theorem limit") and Brockers et al. 2026 (abstract) confirm both sentences. |
| App. I.7 | Added \pre to Pascanu et al. 2025 | arXiv preprint. |

## Residual caveats

1. **Entries kept although not confirmable through the APIs (8).**
   - Blog, forum and report items: schulman2025lora (Thinking Machines Lab blog), bricken2023towards (Transformer Circuits Thread; no Semantic Scholar record and no arXiv version), christiano2021eliciting (ELK report), hubinger2022how (AI Alignment Forum), belrose2024counting (LessWrong / AI Optimists), pope2022shard (LessWrong), wentworth2021testing (LessWrong / AI Alignment Forum). These have no arXiv or DBLP record, and their hosts (for example `thinkingmachines.ai`, `lesswrong.com`) were not reachable through the network proxy.
   - The book watanabe2009algebraic (Cambridge University Press). Semantic Scholar's title match returns a 2009 book of this title, but its record lists the editors of the book series instead of Watanabe, so the author could not be confirmed.
   - All eight are well-known publications whose existence the research notes record with their URLs. They are cited as what they are (blog post, report, book), and the review's rigor labels mark claims resting on them as conceptual or empirical.
2. **Venue from the research notes, not confirmed by Semantic Scholar or arXiv metadata.**
   - anwar2024foundational (TMLR), baker2026structural (ICLR 2026), huang2025self (ICLR 2025), ji2021characterizing (ALT 2021), liu2025understanding (COLM 2025), min2021explicit (ICML 2021), sukenik2024neural (NeurIPS 2024) and zhao2024implicit (COLM 2024).
   - Also martin2026high (JMLR 27) and wang2025persona (ICLR 2026); for these two the notes cite the JMLR page and the ICLR proceedings page respectively.
   - The papers themselves were confirmed on arXiv.
3. **Author order of betley2026training.** The bib follows the notes, which cite the Nature author copy: Betley, Warncke, Sztyber-Betley, Tan, .... Semantic Scholar's merged record lists the authors in arXiv order (Betley, Tan, Warncke, ...). The Nature page itself could not be reached, so the order is unconfirmed.
4. **DBLP not used.** DBLP was unavailable (bot challenge), so venue checks rely on Semantic Scholar (which embeds DBLP keys), arXiv comments and journal references, and the notes.
5. **Untouched appendix prose.** Claims outside the main body and the formal statements were spot-checked (all hedge-marked passages, and every appendix-only citation to a formerly `unverified` entry, against abstracts), not checked exhaustively against full texts. Appendix J (open problems) and the conjectures and elementary propositions labelled as the review's own were not changed.

## Regenerated Markdown

`implicit_bias_review.md` is now generated from the LaTeX source by `make md` (`tools/tex2md.py`, which uses pandoc with its default Chicago author-date citation style). The output keeps the conventions of the earlier hand-converted version in `reports/`:

- `$`/`$$` math, with `<`, `>`, `\{`, `\}` and pipes inside math rewritten so that GitHub renders tables and math;
- author-year citations;
- a plain-text reference list between the main body and the appendix;
- explicit section, theorem and table numbers.

Compared with the earlier version, the new file has the same 1,487 lines, the same heading structure, 53 table lines and 357 references. The differences are the edits listed above, the normalized journal fields (for example "*Nature* 649: 584–89" instead of "*Nature, 649:584–589*"), DOIs now shown for entries that have them, and the front matter, which now points to this directory. The old copy `reports/Implicit biases in deep networks.md` was removed.
