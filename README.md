# implicit_bias

Research project on implicit biases in deep neural networks and their relevance to alignment.

## Literature review

**Implicit Biases in Deep Networks: From Linear Models to Frontier Models, with Implications for Alignment** (December 2026)

- [PDF](literature_review/implicit_bias_review.pdf): 5-page main body (pp. 3–7), then references, then Appendices A–K.
- [Markdown version](literature_review/implicit_bias_review.md), which renders on GitHub.
- [LaTeX source](literature_review/implicit_bias_review.tex) and [bibliography](literature_review/references.bib) (357 entries).

The main body has six sections:

1. Definition and taxonomy of implicit bias: its sources, how it is characterized, parameter space vs. function space, and lazy vs. rich regimes.
2. Results by architecture, with a summary table: linear models and optimizer geometry; diagonal and deep linear networks and matrix factorization; deep polynomial networks; tensor networks (CP, Tucker, tensor-train, and tree/hierarchical); ReLU networks; transformers.
3. Implicit bias under reinforcement learning: deep linear and linear models trained with temporal-difference learning and policy gradient, and RL fine-tuning of LLMs (RLHF, DPO, RLVR).
4. Implicit biases of frontier models.
5. Cross-cutting insights.
6. Fourteen open questions on implicit bias for alignment.

Each claim carries a rigor label: [P] proved in a stated model, [C] conjecture, [E] controlled experiment, [O] observational, [A] conceptual argument, [prelim.] 2025–2026 preprint.

The appendices give the formal statements with their assumptions, more detail on each architecture, extra tables, more technical open problems, and an annotated reading list.

### Citation audit

Every bibliography entry was checked against arXiv and Semantic Scholar, and every claim cited in the main body and in the formal statements was checked against the paper's abstract or text. Corrections, rewordings and the few remaining caveats are logged in [`literature_review/citation_audit.md`](literature_review/citation_audit.md). The main caveat: 8 blog, forum, report or book entries could not be confirmed automatically.

### Building

```bash
cd literature_review
make pdf
make md
```

Requires TeX Live (`latexmk`, `pdflatex`, `bibtex`), `pandoc` and `python3`.

## The counting argument for scheming, formalized

**The Counting Argument for Scheming, Formalized: Count, Complexity, and What Black-Box Selection Can Supply** (December 2026)

- [PDF](counting_argument/counting_argument.pdf): main body of about seven and a half pages (pp. 1–8), then references, then Appendices A–I.
- [Markdown version](counting_argument/counting_argument.md), which renders on GitHub.
- [LaTeX source](counting_argument/counting_argument.tex) with one file per appendix (`app_*.tex`), and the [additional bibliography](counting_argument/references_extra.bib) (33 entries; the report also cites 24 entries of the review's bibliography).

The report takes up open question Q11 of the review. It models training as an inductive prior over models reweighted by exp(−budget × oversight loss), where the loss sees only behaviour on scored inputs, and derives one formula for the probability that the selected model is a schemer:

Pr(schemer) ≤ σ(C − Σ), where C is the log prior odds of defecting goals among the goals that oversight cannot see (the count) and Σ is the selection supplied against schemers in nats (their extra description length, plus budget times their extra loss, plus the evidence from evaluations).

The main body has eight sections:

1. The informal argument, what it lacks, and the formula with a running example.
2. Setup: selection as a reweighted prior, and when that form is exact.
3. Result 1: count and complexity are one quantity, a log prior mass. Counting is valid under the training measure and vacuous under the uniform measure over functions.
4. Result 2: goals that oversight cannot see keep their prior share at every budget. Loss decides first, then degeneracy (learning coefficients), then prior mass; the counting argument concerns the one comparison the first two leave tied.
5. Result 3: black-box evaluation is a hypothesis test that the model runs against its overseer. The evidence it supplies falls like exp(−d′²/2) in the model's ability to tell evaluation from deployment, and linearly in the rarity of defection.
6. Result 4: scaling and takeoff. If strategic competence and discrimination grow with capability, the probability of a schemer tends to the prior share of defecting goals. A chain-of-trust model gives a minimum number of trusted generations. The argument is restated as five premises.
7. The residual count, where the inductive bias of training enters: five candidate goal priors and the count each implies.
8. Cruxes, five proposed measurements (E1–E5), other approaches, and a bottom line.

What is proved, assumed and open. Proved in the stated model [P]: the formula, goal screening, the bounds on evidence from evaluations, and the collapse to the count. Assumed: that training acts as a reweighted prior, that goals are separable from the capabilities the loss sees (the "goal slot"), and that capability brings strategic competence and discrimination. Open: the prior share of defecting goals itself, which the report shows can be bounded, can be small, and can be measured, but does not estimate.

The appendices give proofs (A–D), the candidate goal priors (E), twelve numerical checks of the formulas (F), the relation to earlier arguments by Carlsmith, Hubinger, and Belrose and Pope (G), limits, experiment designs and open problems (H), and notation (I).

### Checks

- `counting_argument/code/checks.py` compares each formula with an independent computation (exhaustive enumeration, Monte Carlo, quadrature or linear programming). All twelve checks pass; results are in `counting_argument/code/checks_output.json`. The checks validate the mathematics of the stated models, not whether those models describe frontier training.
- The figures are drawn from closed forms in `counting_argument/code/model.py`; they are not data.
- [`counting_argument/reference_check.md`](counting_argument/reference_check.md) records how the new references were checked and which were checked less fully.

### Building

```bash
cd counting_argument
make pdf
make md
make checks
make figures
```

Requires TeX Live (`latexmk`, `pdflatex`, `bibtex`), `pandoc`, and `python3` with `numpy`, `scipy` and `matplotlib`.

## Repository layout

- `counting_argument/`: the report (`.tex`, `app_*.tex`, `.bib`, `.pdf`, `.md`), its figures, the code for the checks and figures, the reference check, a `Makefile`, and `tools/tex2md.py`.

- `literature_review/`: the review (`.tex`, `.bib`, `.pdf`, `.md`), the citation audit, a `Makefile`, and `tools/tex2md.py` (LaTeX-to-Markdown conversion).
- `research_notes/Implicit biases in deep networks/`: the topic notes the review was written from (foundations and deep linear networks, polynomial and tensor networks, ReLU networks, transformers, reinforcement learning, frontier models and alignment). Their verification tags predate the audit; the review and its bibliography are authoritative.
