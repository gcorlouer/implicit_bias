# Reference check for the counting-argument report

Checked on 15 and 16 December 2026.

The report cites 57 sources. 24 come from the review's bibliography (`../literature_review/references.bib`), which is covered by `../literature_review/citation_audit.md`. The other 33 are new and are in `references_extra.bib`. This note covers the 33 new entries and the numbers and quotations the report uses as evidence.

## Method

- arXiv papers: the arXiv abstract page for authors, title and dates; the PDF or HTML full text for statements, numbers and quotations.
- LessWrong and Alignment Forum posts and comments: the site's own API, read as raw text.
- System cards: the publisher's PDF.
- Journal articles and books: publisher or Crossref records, and the article text where it was open.
- Quotations in the report are verbatim from the text that was read.

## Read in the primary text

| Source | What the report takes from it |
|:--|:--|
| Carlsmith (2023) | the strict and hazy counting arguments, the 2^100 example, the remark that the hazy version is "unprincipled and informal", slack, goal guarding, the 25% estimate |
| Hubinger (2022); Hubinger et al. (2019) | the three model classes, high and low path dependence, "bits underwater", the RSA-2048 example |
| Belrose and Pope (2024) and its comment thread, including Hubinger (2024) | the memorization parody; the reply that the count is over parameterizations; both sides' statements about parameter space |
| Xu (2020); Papenhausen (2026) | attribution of the argument; the state of the discussion |
| Dingle et al. (2018) | the simplicity-bias bound, which the paper presents as an approximate upper bound |
| Mandt et al. (2017); Welling and Teh (2011) | stationary laws of SGD and Langevin dynamics, with their assumptions |
| Dong, Roth and Su (2022) | the trade-off function; numbering from arXiv v3 |
| Goldwasser et al. (2022); Christiano et al. (2025) | undetectable planted backdoors; the backdoor-defence game; statements from the arXiv versions |
| Shalizi (2009); Harper (2009); Kakade (2001); Agarwal et al. (2021) | the replicator and Bayes correspondence; natural policy gradient as multiplicative weights (the explicit update is Lemma 15 of Agarwal et al.) |
| Bissiri et al. (2016) | the Gibbs posterior as a coherent update; arXiv v2 |
| Maurer (2004) | the PAC-Bayes bound of Theorem 5 and its conditions; arXiv version |
| Needham et al. (2025); Li et al. (2026) | AUC values for telling evaluation from deployment |
| Schoen et al. (2025) | verbalized evaluation awareness before and after capability training; anti-scheming results |
| Greenblatt et al. (2024), alignment faking | rates before and after reinforcement learning, and the authors' caveats |
| Greenblatt et al. (2024), AI control | protocol numbers; arXiv v5 |
| Williams et al. (2025); Krakovna et al. (2026); Taylor et al. (2025); Vishwarupe et al. (2026); Balesni et al. (2024) | the specific statements cited |
| Anthropic system cards (2026a, 2026b, 2026c) | evaluation-awareness rates; rates in different cards come from different pipelines |
| Soligo et al. (2026); Sheshadri et al. (2025); Pepin Lehalleur et al. (2025) | re-read for the statements this report adds to what the review says |

## Checked less fully

- Chiang et al. (2023): authors, venue and abstract confirmed; the body was not read.
- Wolpert (1996): Crossref record and abstract only. The report uses it only for the no-free-lunch setting.
- Levin (1974); Li and Vitányi (2019); Bingham, Goldie and Teugels (1987); Green and Swets (1966): bibliographic details confirmed from publisher, registry or citing records; the texts were not opened. The report cites no theorem numbers from them. The statements it uses (the coding theorem, Karamata's Tauberian theorem, AUC = Φ(d′/√2) for the equal-variance normal model) were confirmed in other sources that state them.
- Lehmann and Romano (2005): cited from memory as the standard reference for the Neyman-Pearson lemma. The publisher page could not be opened.
- Kakade (2001): no page range is given, because none could be confirmed.

## Corrections and caveats from the check

- The explicit multiplicative-weights form of natural policy gradient is cited to Agarwal et al. (2021) together with Kakade (2001), not to Kakade alone.
- Goldwasser et al. (2022) is described as a backdoor planted by an adversarial trainer, undetectable to black-box tests under a cryptographic assumption. It is not a statement about gradient descent.
- The bound of Dingle et al. (2018) is stated as approximate.
- The relation between the trade-off function here and that of Dong, Roth and Su is stated exactly: T(p) here equals theirs at 1 − p.
- The AUC of 0.83 from Needham et al. is the figure the abstract highlights; the largest value in the paper's table is 0.834.
- A sentence saying that the backdoor paper of Christiano et al. was motivated by deceptive alignment was removed, because it was not confirmed.

## Searched for and not found

No published formalization of the counting argument as a comparison of parameter-space measure, learning coefficient or basin volume between schemers and non-schemers at equal training loss, and no measurement of a local learning coefficient on a backdoored or alignment-faking model against a clean control. A search cannot prove absence.
