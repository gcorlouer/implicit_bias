# implicit_bias

Research project on implicit biases in deep neural networks and their relevance to alignment.

## Research report

**Implicit Bias as Selection Along Fibers: A Deep-Learning-Native Formalization, with Application to Scheming** (December 2026)

- [PDF](research_report/implicit_bias_formalization.pdf): 39 pages. Title, abstract and contents on p. 1; 5-page main body (pp. 2–6); references; Appendices A–K with all proofs and technical details.
- [LaTeX source](research_report/implicit_bias_formalization.tex). It reuses the review's bibliography and adds [`research_report/extra.bib`](research_report/extra.bib).
- [Numerical checks](research_report/code/checks.py), their stored [results](research_report/results/checks.json) and [printed summary](research_report/results/checks_stdout.txt), and the [figure script](research_report/code/make_figures.py).

The report asks how to define implicit bias for the training processes that produce frontier models (finite time, Adam, on-policy RL, a pretrained starting point), where the Bayesian large-sample theory does not apply. In outline:

1. **Definitions.** A training process is a Markov chain on parameters. Its implicit bias is the law it induces along *fibers* of constant training behavior. Updates computed by backpropagation lie in a *horizontal* space fixed by the optimizer's metric, which gives three measurable quantities: a selection coefficient, a visibility index and an order coefficient.
2. **Selection laws.** In solvable models the report derives closed forms that play the role of the free-energy formula: a race law for redundant mechanisms, odds laws for policy optimization over equally rewarded strategies, a lock-in criterion, and their dependence on the optimizer (sign descent and Adam). The Bayesian formula is recovered as one corner.
3. **Scheming.** Aligned models, misgeneralizers, reward seekers and schemers are defined as behavioral types over overseen and unobserved contexts. The counting, simplicity, speed, path-dependence, goal-guarding and persona-selection arguments are each mapped to a formal object.
4. **Shaping and measuring.** Levers that change the selection law without changing training behavior, monitors that cost a few gradient evaluations, and six predictions with refutation criteria.

Status of the claims: the geometric statements are elementary and proved; the selection laws are proved for toy models and checked numerically; the reading of mechanisms in real networks as pathways is an assumption. The report does not decide whether frontier training favors schemers. It reduces the question to four measurements (Appendix G.4).

### Building and reproducing

```bash
cd research_report
make            # build the PDF
make checks     # re-run the ten numerical checks (NumPy only)
make figures    # redraw the figure (Matplotlib)
```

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

## Repository layout

- `research_report/`: the formalization report (`.tex`, `.pdf`, `extra.bib`), a `Makefile`, `code/` (numerical checks and figure script), `results/` (stored outputs) and `figures/`.
- `literature_review/`: the review (`.tex`, `.bib`, `.pdf`, `.md`), the citation audit, a `Makefile`, and `tools/tex2md.py` (LaTeX-to-Markdown conversion).
- `research_notes/Implicit biases in deep networks/`: the topic notes the review was written from (foundations and deep linear networks, polynomial and tensor networks, ReLU networks, transformers, reinforcement learning, frontier models and alignment). Their verification tags predate the audit; the review and its bibliography are authoritative.
