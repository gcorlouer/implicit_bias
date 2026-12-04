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

## Repository layout

- `literature_review/`: the review (`.tex`, `.bib`, `.pdf`, `.md`), the citation audit, a `Makefile`, and `tools/tex2md.py` (LaTeX-to-Markdown conversion).
- `research_notes/Implicit biases in deep networks/`: the topic notes the review was written from (foundations and deep linear networks, polynomial and tensor networks, ReLU networks, transformers, reinforcement learning, frontier models and alignment). Their verification tags predate the audit; the review and its bibliography are authoritative.
