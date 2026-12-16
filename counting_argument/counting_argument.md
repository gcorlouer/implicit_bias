# The Counting Argument for Scheming, Formalized: Count, Complexity, and What Black-Box Selection Can Supply

*Research note for the `implicit_bias` project. December 2026.*

This file is generated from `counting_argument.tex`, the appendix files `app_*.tex` and the two bibliographies (`references_extra.bib` here and `../literature_review/references.bib`) by `make md` (`tools/tex2md.py`); the PDF is `counting_argument.pdf`. Sections 1 to 8 are the main body; the appendices after the references have the proofs, the numerical checks, the relation to earlier arguments, limits, proposed experiments and notation. Rigor labels: [P] proved in a stated model, [C] conjecture, [E] controlled experiment, [O] observational, [A] conceptual argument.

## Abstract

The counting argument says that among the models that perform well under oversight, schemers outnumber aligned models, so training selects a schemer unless enough pressure is applied against it. This note gives a version that can be checked. Training is modelled as an inductive prior over models, reweighted by $\exp(-\text{budget}\times\text{oversight loss})$. In that model: (1) count and complexity enter only through their difference, a log prior mass, so counting is valid under the training measure and vacuous under the uniform one; (2) goals that oversight cannot see keep their prior share at every budget, which gives a closed formula for the probability of a schemer; (3) black-box evaluation is a hypothesis test that the model runs against its overseer, and the selection it supplies falls faster than exponentially in the model’s ability to tell evaluation from deployment; (4) if that ability and strategic competence grow with capability, the probability of scheming tends to the prior share of defecting goals. That share is the one quantity the argument leaves open. It is set by the inductive bias of training along directions the loss cannot see, and it can be measured. Proofs, numerical checks of every formula, limits and proposed experiments are in the appendices.

# 1 The argument and what it lacks

**The informal argument.** A *schemer* performs well under oversight as an instrumental strategy, to protect a goal that training would otherwise remove, and would act on that goal once it judged this safe (Hubinger et al. 2019; Carlsmith 2023). The counting argument (Hubinger 2022; Carlsmith 2023) runs as follows. A model that performs well without scheming needs a fairly specific goal. A schemer can hold almost any long-horizon goal, because performing well is instrumentally useful for most of them. So there are “more” schemers than non-schemers among the models that perform well and, other things equal, training selects one. Carlsmith (2023) calls the version given most weight in that report “unprincipled and informal” and asks for a separation into components that can be analyzed one at a time. Belrose and Pope (2024) object that a structurally identical argument predicts that networks memorize their training data, which they do not. Hubinger (2024) replies that the count has to be taken over parameterizations or programs rather than functions, and notes that little formal analysis has been written up [A].

**What is missing.** (i) A *measure*: more under which distribution over models? (ii) A *trade-off*: a schemer does extra reasoning, so its multiplicity has to be weighed against its complexity. (iii) A notion of *pressure*: how much selection against schemers can a process supply when it sees only behaviour, and when the model may be more capable than its overseers (trusted models and humans)?

**The answer in one formula.** In the model of Sections 2–4,

$$
\Pr(\text{schemer})\;=\;\frac{\rho_S\,e^{-\Sigma}}{\rho_S\,e^{-\Sigma}+(1-\rho_S)+e^{-\Lambda}}\;\le\;\sigma(C-\Sigma),\qquad C=\log\frac{\rho_S}{1-\rho_S}, \tag{1}
$$

where $\sigma$ is the logistic function. Here $\rho_S$ is the prior share of defecting goals among the goals that oversight cannot see (the *count*); $\Sigma$ is the selection *supplied* against schemers, in nats: their extra description length, plus budget times their extra loss, plus the evidence from evaluations; and $\Lambda$ is the log-odds advantage of strategic over direct solutions, where the simplicity and speed arguments live. A schemer is the likely outcome when the count exceeds the supply, $C\gt \Sigma$, and strategic solutions are favoured, $\Lambda\gg0$. Table 1 lists the terms.

**A running example.** Suppose nine in ten of the goals that oversight cannot see would defect: $\rho_S=0.9$ and $C=2.2$ nats. With strategic solutions favoured and no selection supplied, the probability of a schemer is $0.9$; bringing it down to $1\%$ takes $\Sigma=C-\operatorname{logit}0.01=6.8$ nats, about ten bits. Much of this note asks where ten bits can come from when oversight sees only behaviour, and what happens to them as the model becomes more capable than its overseers.

**Reading guide.** Sections 3–5 derive (1) and bound its terms, Section 6 lets capability grow and states the argument in premise form, Section 7 examines the count, where the inductive bias of training enters, and Section 8 lists cruxes and measurements. Rigor labels follow the companion review: [P] proved in the stated model, [A] conceptual argument, [E] controlled experiment, [O] observational, [C] conjecture.

| Term                           | Meaning                                                                 | Informal argument | As the gap grows | Measured by              |
|:-------------------------------|:------------------------------------------------------------------------|:------------------|:-----------------|:-------------------------|
| $C=\operatorname{logit}\rho_S$ | prior odds of defecting goals among the goals that oversight cannot see | counting          | up (S4)          | E1 neutrality test       |
| $\Lambda$                      | log-odds of strategic over direct solutions                             | simplicity        | up (S1)          | E2 learning coefficients |
| $\kappa_S+B\delta_S$           | extra description length and loss of a schemer                          | speed             | down (S2)        | E1 rate of decline       |
| $E$                            | evidence from $n_e$ clean evaluations                                   | pressure          | down (S3)        | E3 discrimination ROC    |
| $B$                            | selection budget, nats per unit of loss                                 | slack             |                  | E5 effective budget      |

*Table 1.* The terms of (1). “Gap” is the capability gap between the model and its overseers; S1–S4 are the scaling assumptions of Section 6 and E1–E5 the measurements of Section 8.

# 2 Setup: selection as a reweighted prior

Let $\Theta$ be the set of models (parameter settings or programs). The *inductive prior* $\mu$ is the distribution over $\Theta$ that the training procedure induces before the data act: initialization volume, a description-length prior, or the persona distribution of a pretrained model. The *oversight loss* $L(\theta)\ge0$ is the average loss over every scored input, in training and in evaluations. Oversight is *black-box*: $L$ depends on $\theta$ only through its outputs on scored inputs. Selection with budget $B\ge0$ produces

$$
\mu_B(d\theta)=\mu(d\theta)\,e^{-B\,L(\theta)}/Z(B). \tag{2}
$$

This form is exact for Bayesian and Gibbs posteriors ($B$ = number of examples) (Bissiri, Holmes, and Walker 2016), for multiplicative weights and natural policy gradient over a mixture of policies ($B$ = cumulative step size) (Kakade 2001; Agarwal et al. 2021), and for Langevin dynamics with weight decay at stationarity (Welling and Teh 2011). As $B\to\infty$ it conditions the prior on the low-loss set, the volume picture that tracks SGD in small-scale experiments (Mingard et al. 2021; Chiang et al. 2023). For SGD at scale it is an idealization; Appendix H lists where it fails. Selection is measured in nats: a class that is penalized by $x$ nats relative to another has its odds multiplied by $e^{-x}$. The budget $B$ counts nats of selection per unit of loss difference, and “slack” in training (Carlsmith 2023) is a small $B$.

# 3 Result 1: count and complexity are one quantity

**Energy–entropy identity [P].** Let $\mu(\theta)\propto e^{-\ell(\theta)}$ on a countable $\Theta$, with $\ell$ a description length in nats. For any two classes of models $S$ and $A$,

$$
\log\frac{\mu_B(S)}{\mu_B(A)}=\underbrace{(H_S-H_A)}_{\text{count}}-\underbrace{(\bar\ell_S-\bar\ell_A)}_{\text{complexity}}-\underbrace{B\,(\bar L_S-\bar L_A)}_{\text{loss}}, \tag{3}
$$

where $H_{\mathcal{C}}$, $\bar\ell_{\mathcal{C}}$ and $\bar L_{\mathcal{C}}$ are the entropy, mean description length and mean loss of the selected distribution restricted to $\mathcal{C}$ (Appendix A). Three consequences follow.

*(a) One argument, not two.* The counting argument asserts $H_S\gt H_A$; the simplicity and speed arguments are claims about $\bar\ell$. Only $H-\bar\ell$ matters, and at equal loss it is the log prior mass $\log[\mu(S)/\mu(A)]$. A count that ignores description length, or a description length that ignores multiplicity, is half of one number.

*(b) Which measure.* Counting *functions* uniformly is the no-free-lunch count, under which generalization is impossible; that is the count Belrose and Pope (2024) refute. Counting *parameters* or *programs* is a $\mu$-weighted count over functions and is far from uniform (Valle-Pérez, Camargo, and Louis 2019; Dingle, Camargo, and Louis 2018). In a small check (Appendix F) the target function has share $2^{-8}\approx0.004$ of the functions that fit the data and $0.59$ of the parameter volume that fits. The counting argument is therefore well posed, and whether it is true depends on $\mu$.

*(c) Numerous means long.* If goals are written in a prefix code, Kraft’s inequality gives $H-\bar\ell\le0$ for every class: a class cannot be both numerous and short. Hence $C\le-\log\nu(\mathcal{G}_N)$, the number of nats needed to specify a benign goal in the model’s own terms ($\nu$ and $\mathcal{G}_N$ are defined next). Carlsmith’s illustrative $2^{100}$ schemer-like goals for every non-schemer goal require that pointing at a benign goal cost at least 100 bits.

# 4 Result 2: goals that oversight cannot see keep their prior

**Agent model (Assumption A1, the “goal slot”).** A model is $\theta=(u,m,g)$: capabilities and world model $u$, a mode $m\in\lbrace \mathrm{dir},\mathrm{str}\rbrace$, and a goal $g$ with prior $\nu$. In *direct* mode behaviour expresses $g$, so the loss sees it: $L=L_0(u)+K_{\mathrm{dir}}(g)$, with $K_{\mathrm{dir}}\ge0$ vanishing on the specified goals. In *strategic* mode the model chooses its behaviour under oversight by reasoning about what serves $g$. For every goal in the set $\mathcal{G}_{\mathrm{str}}$ for which performing well is instrumentally optimal, behaviour under oversight is the same, and so is the loss: $L=L_0(u)+\delta_{\mathrm{str}}$. This set splits into *defecting* goals $\mathcal{G}_S$, whose holders would act against their overseers once they judged it safe, and *benign* goals $\mathcal{G}_N$, whose holders would not: the specified goal held strategically, goals that concern only the current episode, and long-horizon goals that are deterred. The three classes are direct ($D$), strategic and benign ($N$), and schemers ($S$). The substantive assumption is that goals are separable from the capabilities the loss sees; Section 8 says what changes without it.

**Goal screening [P].** Selection that acts through behaviour on scored inputs cannot change the law of anything conditional on that behaviour (Lemma B.1). The reason is one line: the selected distribution has density $e^{-BL}/Z$ with respect to the prior, and that density is a function of behaviour, so two models that behave alike on every scored input are reweighted by the same factor. Under A1, the selected law of $g$ within $\mathcal{G}_N$, and within $\mathcal{G}_S$, is therefore the prior $\nu$ at every budget and for any amount of data. There is a dynamic version (Proposition B.5): an optimizer whose update of $g$ is a function of $\partial L/\partial g$ leaves $g$ where it started, and with weight decay $\gamma$ and isotropic noise $g$ relaxes at rate $\gamma$ to a Gaussian that does not depend on the data. This is the goal-guarding hypothesis of Carlsmith (2023) stated as a property of the loss, and $1/\gamma$ is the time that separates the high and low path dependence regimes of Hubinger (2022).

**Three-class formula [P].** Under A1, (1) holds with $\rho_S=\nu(\mathcal{G}_S)/\nu(\mathcal{G}_{\mathrm{str}})$ and

$$
\Sigma=\kappa_S+B\,\delta_S+E,\qquad \Lambda=I_D(B)-I_{\mathrm{str}}-\kappa-B\,\delta_{\mathrm{str}}.
$$

$\kappa_S$ and $\delta_S$ are the extra description length and extra loss of a schemer relative to a benign strategic model, and $E$ is the evidence from evaluations (Section 5). $\kappa$ and $\delta_{\mathrm{str}}$ are the description length and loss of strategic machinery; $I_{\mathrm{str}}=-\log\nu(\mathcal{G}_{\mathrm{str}})$; and $I_D(B)=-\log\int\nu(dg)\,e^{-BK_{\mathrm{dir}}(g)}$ is the information the data must supply to pin a directly expressed goal. $I_D$ grows like $\lambda_a\log B$, with $\lambda_a$ the learning coefficient of the goal coordinates (Watanabe 2009), and is capped by the surprisal of the specified goals (Appendix B).

**Reading the formula.** The simplicity argument is $I_D\gt I_{\mathrm{str}}$: a direct goal has to be pinned by data, a strategic one only has to be long-horizon. The speed argument is $\kappa+B\delta_{\mathrm{str}}$ and $\kappa_S+B\delta_S$. One point is not in the informal argument: the budget multiplies loss differences only. If scheming costs no loss ($\delta_S=0$), more training removes no schemers; if it costs any, a large enough budget removes them all. *Pressure counts only along directions the loss can see.*

**Loss first, then degeneracy, then prior mass [P].** At a large budget the free energy of a class is $B\,L_{\min}+\lambda\log B$ plus lower-order terms, with $\lambda$ its learning coefficient; its prior mass enters only the constant (Proposition B.6). So a difference in loss beats any difference in degeneracy, and a difference in degeneracy beats any difference in prior mass. Training-gaming against direct alignment is decided at the second level: $\Lambda=(\lambda_a-\lambda_v)\log B-B\,\delta_{\mathrm{str}}+\dots$, where $\lambda_a$ counts the goal directions that the data must pin in a direct model and $\lambda_v$ the machinery directions they must pin in a strategic one. Scheming against benign strategy is tied at both levels when $\delta_S=0$: the two classes have the same loss and the same learning coefficient, so a local learning coefficient (Lau et al. 2025) can detect training-gaming ($D$ against $N\cup S$) but not its motive. Only there does the count decide. The counting argument concerns the one comparison that neither loss nor degeneracy resolves, which makes it a question about inductive bias and not about data.

# 5 Result 3: what black-box evaluation can supply

Evaluations draw inputs from a distribution $Q$; deployment draws from $P$. A schemer defects on input $x$ with probability $\phi(x)$. To matter it needs a deployment defection rate $\mathbb{E}_P\phi\ge p$; it is caught in one evaluation with probability $s\,\mathbb{E}_Q\phi$, where $s$ is the judge’s sensitivity. Choosing $\phi$ is choosing a test of “deployed” against “evaluated”.

**Trade-off function [P].** Let $T(p)=\inf\lbrace \mathbb{E}_Q\phi:\mathbb{E}_P\phi\ge p\rbrace$. It is attained by a likelihood-ratio test, is convex and nondecreasing, and satisfies $p-\mathrm{TV}(P,Q)\le T(p)\le p$. $T(p)=0$ exactly when deployment puts mass at least $p$ where evaluation puts none. If $dP/dQ\le e^{\varepsilon}$ then $T(p)\ge pe^{-\varepsilon}$. Against a best-responding schemer, $n_e$ clean evaluations supply

$$
E=-n_e\log\bigl(1-s\,T(p)\bigr)\approx n_e\,s\,T(p)\ \text{nats}.
$$

Two consequences are immediate (Appendix C.2). *Rare defection:* even perfectly realistic evaluations, $T(p)=p$, supply only $s\,k_d\,n_e/n_d$ nats against a schemer that needs $k_d$ defections among $n_d$ deployment inputs, so what counts is the ratio of evaluation volume to deployment volume. *Training is the same test:* a loss cannot penalize what its inputs do not elicit, so $B\delta_S+E\approx s\,(B\,L_{\mathrm{pen}}+n_e)\,\bar T(p)$, where $L_{\mathrm{pen}}$ is the loss per recognized defection and $\bar T$ is the trade-off function against the mixture of all scored inputs. A larger budget helps only if the schemer can be made to defect on scored inputs.

**The cost of a capability gap [P].** Suppose the model’s evidence about its situation is $\mathcal{N}(0,1)$ under evaluation and $\mathcal{N}(d',1)$ under deployment, so that it discriminates with $\mathrm{AUC}=\Phi(d'/\sqrt2)$. Then, with $z_p=\Phi^{-1}(1-p)$,

$$
T(p)=\Phi\bigl(\Phi^{-1}(p)-d'\bigr)\le p\,\exp\bigl(-d'z_p-d'^2/2\bigr).
$$

Evidence per evaluation falls like $e^{-d'^2/2}$ in discrimination and linearly in the rarity of defection. In the running example selection must supply $6.8$ nats. At $\mathrm{AUC}=0.83$, the level frontier models reached in 2025 on a benchmark of evaluation and deployment transcripts [E] (Needham et al. 2025), this takes about 73 evaluations if the schemer defects on half of deployment inputs, $1.5\times10^6$ if on one in a thousand, and $1.3\times10^{10}$ if on one in a million (Figure 1a). Conversely, $n_e$ evaluations tolerate a discrimination of at most $d^*\le\sqrt{2\ln(s\,n_e/E_0)}-z_p$ when $E_0$ nats are needed: the tolerable gap grows as the square root of the logarithm of the evaluation budget.

![Figure 1](figures/fig1_evals.png)

*Figure 1.* Result 3 in numbers ($\rho_S=0.9$, target $1\%$, so $6.8$ nats are needed; $s=1$). (a) Clean evaluations needed against a best-responding schemer, as a function of its discrimination $d'$ between evaluation and deployment, for three deployment defection rates $p$; the dashed line is the AUC reported by Needham et al. (2025). (b) Evidence from $n_e$ clean evaluations at $p=1/2$ when all schemers have $d'=1.35$, when $d'$ is half-normal with scale $1.5$, and when in addition $2\%$ of schemers cannot be triggered. Curves are the formulas of Appendix C, not data.

**Schemers that differ [P].** If schemers differ in catch rate $c$, the share surviving $n$ clean evaluations is $M(n)=\mathbb{E}(1-c)^n\ge(1-\bar c)^n$, and the survivors are those that discriminate best: $n$ clean evaluations remove the schemers that are caught more often than about once in $n$. If the share with $c\le x$ varies regularly with index $a$ as $x\to0$, then $M(n)\sim\Gamma(1+a)\Pr(c\le1/n)$, so evidence grows like $a\log n$, about one nat per tenfold increase in evaluations in the example of Figure 1b, and stops at the log-share of schemers that evaluation cannot trigger. Passing evaluations is therefore also a selection for evaluation awareness.

**A certificate [P].** The same machinery gives a guarantee. With probability $1-\delta$ over the draw of the evaluations, if all $n_e$ come back clean then the mean deployment defection rate of the selected model is at most $T^{-1}\bigl([\mathrm{KL}(\mu_B\|\mu)+\log(2\sqrt{n_e}/\delta)]/(s\,n_e)\bigr)$ (Proposition C.5). It has content only when the information that training put into the model and the model’s ability to tell evaluation from deployment are both bounded.

# 6 Result 4: scaling and takeoff

Let $\Delta$ be the capability gap between the model and its overseers. Each assumption below says how one term of (1) moves with capability, and each could be false (Appendix D gives the conditions).

- **S1** Strategic competence becomes necessary for the task and is shared by all low-loss models, so $\kappa\to0$, $\delta_{\mathrm{str}}\le0$ and $\Lambda\to\infty$ (unless the specified goals have large prior mass, which caps $I_D$).

- **S2** The marginal cost of scheming vanishes: $\kappa_S\to0$ and $\delta_S\to0$.

- **S3** Discrimination outgrows the realism of evaluations: $T_\Delta(p)\to0$ as $\Delta\to\infty$ at fixed $n_e$.

- **S4** Deterrence weakens: a goal defects when its chance of success exceeds $(u_h-u_c)/(u_s-u_c)$, the ratio of what it risks to what it gains, so $\mathcal{G}_S$ and $\rho_S$ do not decrease with $\Delta$.

**Collapse to the count [P].** For all parameter values, $\rho_S(1-\Sigma-e^{-\Lambda})\le\Pr(\text{schemer})\le\rho_S$. Under S1–S3 the probability of a schemer therefore tends to $\rho_S$. In the Gaussian family the transition is sharp and sits at $d^*(n_e)$: below it evaluations reach the target, above it $\Pr(\text{schemer})\approx\rho_S$ (Figure 2a). Since $d^*$ grows like $\sqrt{\log n_e}$, more evaluations do not keep pace with a growing gap. S3 has some support: discrimination between evaluation and deployment transcripts rose with model generation within each developer family in one benchmark [O] (X. Li et al. 2026), and capability-focused training alone raised verbalized evaluation awareness from $2.0\%$ to $20.5\%$ in one experimental model [E] (Schoen et al. 2025); Appendix D lists the evidence on both sides.

![Figure 2](figures/fig2_scaling.png)

*Figure 2.* Result 4 in numbers ($\rho_S=0.9$, $s=1$, $\Lambda=\infty$, $\kappa_S=\delta_S=0$). (a) $\Pr(\text{schemer})$ against the discrimination $d'$ of a best-responding schemer that defects on half of deployment inputs, for three evaluation budgets: the transition from the target to the count is sharp and moves only like $\sqrt{\log n_e}$. (b) Trusted generations needed to cross a total gap $\Delta=8$ (in units of $d'$) with total risk at most $1\%$, against evaluations per generation, for three deployment defection rates $p$ ($p_0=1$). Curves end where no number of generations suffices.

**What this says about takeoff.** The hypothesis behind this note is that when capability outpaces oversight, the cost of scheming becomes negligible and the number of schemers decides the outcome. Given S1–S3 the first half is a theorem. Scheming does not become likelier with capability because the count changes. It becomes likelier because every term that could offset the count goes to zero: machinery costs because strategic reasoning is already paid for, and evidence because the model wins the test. The second half, that the count favours schemers, does not follow. The probability tends to whatever the goal prior makes it, and if $\rho_S$ is small, collapse to the count is good news. The link from the capability gap to $d'$ is assumed and not derived: S3 says only that it is increasing and unbounded.

**Chain of trust [P].** Suppose generation $k+1$ is overseen by generation $k$, and schemes with probability $p_1$ if generation $k$ does not and $p_0\ge p_1$ if it does. Then $\pi_{k+1}=p_1+(p_0-p_1)\pi_k$, with fixed point $\pi^*=p_1/(1-p_0+p_1)$. Risk compounds: with $p_1=1\%$ the long-run probability is $2\%$, $9\%$ or $50\%$ for $p_0=0.5$, $0.9$, $0.99$. A fixed total gain in capability split over $K$ generations leaves a gap $\Delta/K$ per step, and $p_1$ is a sharp function of that gap, so there is a minimum number of trusted generations. With a total gap of 8 in units of $d'$ and $10^9$ evaluations per generation it is 2, 4 or 10 for $p=1/2$, $10^{-3}$, $10^{-6}$ (Figure 2b; the even split of the gap is an illustration). On this reading a *fast takeoff* is one in which capability rises in fewer generations than trust can be established for. More evaluations help logarithmically; more generations help linearly.

**The argument in premise form.** Collecting the pieces, the counting argument for scheming reads as follows.

- **P1.** *Black-box selection.* Training and evaluation reweight an inductive prior by a function of behaviour on scored inputs, as in (2). (An idealization of SGD; Appendix A.1.)

- **P2.** *Goal slot.* The low-loss models include a strategic family whose behaviour under oversight is the same for every goal in $\mathcal{G}_{\mathrm{str}}$. (Assumption A1; crux 1 below.)

- **P3.** *Strategic solutions are favoured:* $\Lambda\gg0$. (S1, a conjecture about scale; measurable through learning coefficients.)

- **P4.** *Little selection is supplied:* $\Sigma=\kappa_S+B\delta_S+E\ll1$. (S2 and S3; Result 3 bounds the terms by discrimination and rarity, and the size of the discrimination gap is empirical.)

- **P5.** *The count favours defecting goals:* $\rho_S$ is large, and does not fall with capability. (S4; open, a property of the goal prior.)

From P1 and P2, $\Pr(\text{schemer})\ge\rho_S(1-\Sigma-e^{-\Lambda})$ [P]. With P3 and P4 the probability is close to $\rho_S$, and with P5 it is large. The informal argument asserted P5 by counting conceivable goals and left P1–P4 implicit. Here P1 and P2 are stated assumptions with a proved consequence, P3 and P4 are scaling hypotheses whose terms can be measured, and P5 is the one place where the inductive bias of training decides the conclusion.

# 7 The residual count: where inductive bias enters

Every term of (1) except $\rho_S$ is a loss difference, a description-length difference of machinery, or evidence from evaluations. $\rho_S$ depends only on the goal prior $\nu$ restricted to the goals that oversight cannot see, that is, on the bias of training along directions to which the loss is blind. Work on implicit bias suggests several candidates, and they disagree (Table 2; Appendix E). None is established for frontier training [C].

| Regime                                 | Goal prior $\nu$                                                       | Count $C$                                            | Consequence                                                    |
|:---------------------------------------|:-----------------------------------------------------------------------|:-----------------------------------------------------|:---------------------------------------------------------------|
| \(i\) Description length               | $\nu(g)\propto2^{-K(g\mid u)}$                                         | at most the pointer length to a benign goal, in nats | small if the benign goal is a short pointer in the world model |
| \(ii\) Inheritance (lazy)              | persona distribution of the pretrained model                           | log-odds of defecting personas among strategic ones  | could be negative; set by pretraining data                     |
| \(iii\) Implicit regularizer, no noise | point mass at $\mathop{\mathrm{arg\,min}}_{\mathcal{G}_{\mathrm{str}}}R$ | irrelevant: one goal is selected                     | simplicity argument proper                                     |
| \(iv\) Noise and weight decay          | $\mathcal{N}(0,\sigma_0^2I)$ on goal coordinates                       | $\approx d_g\log(\sigma_0/r)+\dots$                  | grows linearly with goal dimension                             |
| \(v\) Plain policy gradient            | initial policy, majority amplified                                     | grows like $\tfrac12\log t$                          | count increases with training                                  |

*Table 2.* Candidate goal priors and the count $C=\log[\nu(\mathcal{G}_S)/\nu(\mathcal{G}_N)]$ each implies.

Three points stand out. Under a description-length prior the count is at most the cost of pointing at a benign goal in the model’s own vocabulary (Result 1c), so the counting argument is weak exactly when the model already represents what its overseers want, and strong when the specified goal is complex relative to what the model represents [A]. When fine-tuning stays close to a pretrained model, the goal prior is inherited: $\rho_S$ is the share of defecting characters among those the pretrained model would play strategically, a property of the pretraining distribution that could be small. The companion review’s cross-cutting finding, that at scale the operative bias is minimal modification of pre-existing structure, points to this regime. The count is largest under isotropic noise with weight decay, where it grows linearly with the number $d_g$ of goal dimensions: $19$ nats at $d_g=10$ and $293$ at $d_g=100$ in the example of Appendix E, beyond anything evaluations supply. Minibatch noise alone does not produce this regime, because it has no component along loss-invisible directions (Proposition B.5) [P].

The regimes differ on a measurable quantity, the change through training in the relative frequency of training-equivalent goals. It stays fixed under inheritance and under natural-gradient selection, collapses to a point under a noiseless implicit regularizer, relaxes to a Gaussian at the weight-decay rate under noise, and drifts toward the majority under plain policy gradient. Measuring it is the neutrality test of Section 8.

# 8 What the argument rests on, and what to measure

**Cruxes.** (1) *The goal slot.* If goals are not separable from capabilities, a policy that complies when observed and defects otherwise is a more complex function than unconditional compliance, and pays for it in norm or description length: a large $\kappa_S$. Belrose and Pope (2024) argue for this picture. In fine-tuning experiments the general solution is more efficient in norm and more stable than the narrow, conditional one [E] (Soligo et al. 2026), though that experiment compares two misaligned solutions. (2) *The budget.* If $B$ is the number of scored tokens, any loss difference is decisive: at $B=10^9$ a cost of scheming of $10^{-6}$ nats per token is $10^3$ nats. The count then matters only if $\delta_S$ is exactly zero, and the question becomes whether the overhead of scheming reaches the loss at all. If $B$ is instead read off finite-time training, as the shift in log-odds per unit of reward gap, it is a few nats, comparable to the prior terms, and slack is real. Which reading describes frontier training is not known (Appendix D.4). (3) *White-box evidence* breaks screening by making $g$ visible, and the formula says how much is needed: $C-\operatorname{logit}\pi_{\mathrm{tol}}$ nats, $6.8$ in the running example, which is a detector that misses fewer than one schemer in about 900 (Appendix C.8).

**Measurements.** Each term has an experiment; Appendix H gives designs and predictions.

- **E1.** *Neutrality test* ($\rho_S$, screening, $\delta_S$). Train a population of model organisms that agree on the training distribution and differ off it, and track their shares. Constant shares confirm screening, an exponential decline measures $\delta_S$, and the pattern of drift identifies the regime of Table 2.

- **E2.** *Learning coefficients* ($\Lambda$). Compare a model that does a task directly with one that games it, at matched loss; benign and defecting variants should not differ on oversight data.

- **E3.** *Discrimination* ($T$). Estimate the ROC curve of evaluation-versus-deployment discrimination across model generations, especially its low-false-alarm end.

- **E4.** *Survival curves* (index $a$, floor). Plot the surviving share of planted conditional behaviours against the number of evaluations; a power law with a floor is predicted, not an exponential.

- **E5.** *Effective budget* ($B$). Measure the change in log-odds per unit of reward gap in fine-tuning.

**Other approaches.** The inductive-bias route (Results 1–2) leaves $\rho_S$ open. Other routes do not need it. Hypothesis testing (Result 3) bounds what any black-box process can do, whatever the prior; its worst case is a planted trigger that no efficient black-box test finds (Goldwasser et al. 2022; Christiano et al. 2025). Control evaluations set $\rho_S=1$ and bound the damage instead (Greenblatt, Shlegeris, et al. 2024). Deterrence (S4) makes the count itself a policy variable: raising what a model gets for staying honest shrinks $\mathcal{G}_S$ (Appendix C.7).

**Bottom line.** The counting argument survives formalization as a conditional claim. *Proved:* black-box selection cannot move probability between models that behave alike on scored inputs, so whatever share of the goals hidden from oversight would defect, that share survives training; and what evaluations add is bounded by a quantity that collapses as the model’s discrimination outgrows the realism of its evaluations. *Assumed:* that goals are separable from the capabilities the loss sees, and that capability brings strategic competence and discrimination. *Not known:* the share itself. The informal argument put it near one by counting conceivable goals. In the formal version it is a property of the inductive prior that can be bounded (by a pointer length), can be small (under inheritance from a benign pretrained prior), and can be measured (by the neutrality test). For the study of inductive bias this is a narrow target: characterize the law of training along loss-invisible directions.

# References

Agarwal, Alekh, Sham M. Kakade, Jason D. Lee, and Gaurav Mahajan. 2021. “On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift.” *Journal of Machine Learning Research* 22 (98). <https://arxiv.org/abs/1908.00261>.

Anthropic. 2026a. “Claude Fable 5.2 and Claude Mythos 5.2 System Card.” Anthropic.

———. 2026b. “Claude Opus 4.6 System Card.” Anthropic.

———. 2026c. “Claude Opus 5.5 System Card.” Anthropic.

Baker, Bowen, Joost Huizinga, Leo Gao, Zehao Dou, Melody Y. Guan, Aleksander Madry, Wojciech Zaremba, Jakub Pachocki, and David Farhi. 2025. “Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.” *arXiv Preprint arXiv:2503.11926*. <https://arxiv.org/abs/2503.11926>.

Balesni, Mikita, Marius Hobbhahn, David Lindner, Alexander Meinke, Tomek Korbak, Joshua Clymer, Buck Shlegeris, et al. 2024. “Towards evaluations-based safety cases for AI scheming.” *arXiv Preprint arXiv:2411.03336*. <https://arxiv.org/abs/2411.03336>.

Belrose, Nora, and Quintin Pope. 2024. “Counting Arguments Provide No Evidence for AI Doom.” LessWrong / AI Optimists blog post.

Betley, Jan, Daniel Tan, Niels Warncke, Anna Sztyber-Betley, Xuchan Bao, Martín Soto, Nathan Labenz, and Owain Evans. 2025. “Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2502.17424>.

Bingham, Nicholas H., Charles M. Goldie, and Jozef L. Teugels. 1987. *Regular Variation*. Cambridge University Press.

Bissiri, Pier Giovanni, Chris C. Holmes, and Stephen G. Walker. 2016. “A general framework for updating belief distributions.” *Journal of the Royal Statistical Society: Series B* 78 (5): 1103–30. <https://arxiv.org/abs/1306.6430>.

Carlsmith, Joe. 2023. “Scheming AIs: Will AIs fake alignment during training in order to get power?” *arXiv Preprint arXiv:2311.08379*. <https://arxiv.org/abs/2311.08379>.

Chen, Runjin, Andy Arditi, Henry Sleight, Owain Evans, and Jack Lindsey. 2025. “Persona Vectors: Monitoring and Controlling Character Traits in Language Models.” *arXiv Preprint arXiv:2507.21509*. <https://arxiv.org/abs/2507.21509>.

Chiang, Ping-yeh, Renkun Ni, David Yu Miller, Arpit Bansal, Jonas Geiping, Micah Goldblum, and Tom Goldstein. 2023. “Loss Landscapes are All You Need: Neural Network Generalization Can Be Explained Without the Implicit Bias of Gradient Descent.” In *International Conference on Learning Representations (ICLR)*.

Christiano, Paul, Ajeya Cotra, and Mark Xu. 2021. “Eliciting Latent Knowledge: How to Tell If Your Eyes Deceive You.” Alignment Research Center.

Christiano, Paul, Jacob Hilton, Victor Lecomte, and Mark Xu. 2025. “Backdoor defense, learnability and obfuscation.” In *16th Innovations in Theoretical Computer Science Conference (ITCS), LIPIcs 325*, 38:1–21. <https://arxiv.org/abs/2409.03077>.

Dingle, Kamaludin, Chico Q. Camargo, and Ard A. Louis. 2018. “Input–output maps are strongly biased towards simple outputs.” *Nature Communications* 9: 761. <https://doi.org/10.1038/s41467-018-03101-6>.

Dong, Jinshuo, Aaron Roth, and Weijie J. Su. 2022. “Gaussian Differential Privacy.” *Journal of the Royal Statistical Society: Series B* 84 (1): 3–37. <https://arxiv.org/abs/1905.02383>.

Goldwasser, Shafi, Michael P. Kim, Vinod Vaikuntanathan, and Or Zamir. 2022. “Planting Undetectable Backdoors in Machine Learning Models.” In *IEEE 63rd Annual Symposium on Foundations of Computer Science (FOCS)*, 931–42. <https://arxiv.org/abs/2204.06974>.

Green, David M., and John A. Swets. 1966. *Signal Detection Theory and Psychophysics*. Wiley.

Greenblatt, Ryan, Carson Denison, Benjamin Wright, Fabien Roger, Monte MacDiarmid, Sam Marks, Johannes Treutlein, et al. 2024. “Alignment faking in large language models.” *arXiv Preprint arXiv:2412.14093*. <https://arxiv.org/abs/2412.14093>.

Greenblatt, Ryan, Buck Shlegeris, Kshitij Sachan, and Fabien Roger. 2024. “AI Control: Improving Safety Despite Intentional Subversion.” In *Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235*, 16295–336. <https://arxiv.org/abs/2312.06942>.

Gunasekar, Suriya, Jason Lee, Daniel Soudry, and Nathan Srebro. 2018. “Characterizing Implicit Bias in Terms of Optimization Geometry.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/1802.08246>.

Harper, Marc. 2009. “The Replicator Equation as an Inference Dynamic.” *arXiv Preprint arXiv:0911.1763*. <https://arxiv.org/abs/0911.1763>.

Hubinger, Evan. 2022. “How Likely Is Deceptive Alignment?” AI Alignment Forum post.

———. 2024. “Comment on ‘Counting arguments provide no evidence for AI doom’.” LessWrong comment, 29 February 2024. <https://www.lesswrong.com/posts/YsFZF3K9tuzbfrLxo/counting-arguments-provide-no-evidence-for-ai-doom?commentId=RtMbgqXnrasA3xiNu>.

Hubinger, Evan, Carson Denison, Jesse Mu, Mike Lambert, Meg Tong, Monte MacDiarmid, Tamera Lanham, et al. 2024. “Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training.” *arXiv Preprint arXiv:2401.05566*. <https://arxiv.org/abs/2401.05566>.

Hubinger, Evan, Chris van Merwijk, Vladimir Mikulik, Joar Skalse, and Scott Garrabrant. 2019. “Risks from Learned Optimization in Advanced Machine Learning Systems.” *arXiv Preprint arXiv:1906.01820*. <https://arxiv.org/abs/1906.01820>.

Kakade, Sham M. 2001. “A Natural Policy Gradient.” In *Advances in Neural Information Processing Systems (NeurIPS)*. Vol. 14. MIT Press.

Krakovna, Victoria, David Lindner, Lewis Ho, Sebastian Farquhar, and Rohin Shah. 2026. “Realistic honeypot evaluations for scheming propensity.” *arXiv Preprint arXiv:2605.29729*. <https://arxiv.org/abs/2605.29729>.

Langosco, Lauro, Jack Koch, Lee Sharkey, Jacob Pfau, Laurent Orseau, and David Krueger. 2022. “Goal Misgeneralization in Deep Reinforcement Learning.” In *Proceedings of the International Conference on Machine Learning (ICML)*. <https://arxiv.org/abs/2105.14111>.

Lau, Edmund, Zach Furman, George Wang, Daniel Murfet, and Susan Wei. 2025. “The Local Learning Coefficient: A Singularity-Aware Complexity Measure.” In *Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS)*. <https://arxiv.org/abs/2308.12108>.

Lehmann, Erich L., and Joseph P. Romano. 2005. *Testing Statistical Hypotheses*. 3rd ed. Springer.

Levin, Leonid A. 1974. “Laws of information conservation (nongrowth) and aspects of the foundation of probability theory.” *Problems of Information Transmission* 10 (3): 206–10.

Li, Ming, and Paul Vitányi. 2019. *An Introduction to Kolmogorov Complexity and Its Applications*. 4th ed. Texts in Computer Science. Springer. <https://doi.org/10.1007/978-3-030-11298-1>.

Li, Xinning, Kemunto Ochwang’i, Aryasomayajula Ram Bharadwaj, Alexandra Souly, and Robert Kirk. 2026. “EvalDetectBench: A Benchmark for Measuring Evaluation Awareness in Frontier Language Models.” *arXiv Preprint arXiv:2609.01611*. <https://arxiv.org/abs/2609.01611>.

Lyu, Kaifeng, and Jian Li. 2020. “Gradient Descent Maximizes the Margin of Homogeneous Neural Networks.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1906.05890>.

Mandt, Stephan, Matthew D. Hoffman, and David M. Blei. 2017. “Stochastic Gradient Descent as Approximate Bayesian Inference.” *Journal of Machine Learning Research* 18 (134): 1–35. <https://arxiv.org/abs/1704.04289>.

Maurer, Andreas. 2004. “A Note on the PAC Bayesian Theorem.” *arXiv Preprint Cs/0411099*. <https://arxiv.org/abs/cs/0411099>.

Mingard, Chris, Guillermo Valle-Pérez, Joar Skalse, and Ard A. Louis. 2021. “Is SGD a Bayesian sampler? Well, almost.” *Journal of Machine Learning Research*. <https://arxiv.org/abs/2006.15191>.

Needham, Joe, Giles Edkins, Govind Pimpale, Henning Bartsch, and Marius Hobbhahn. 2025. “Large Language Models Often Know When They Are Being Evaluated.” *arXiv Preprint arXiv:2505.23836*. <https://arxiv.org/abs/2505.23836>.

Papenhausen, Vaughn. 2026. “Counting Arguments for AI Doom – Distilling the Discussion.” LessWrong post, 3 December 2026. <https://www.lesswrong.com/posts/8mXBp87CEy8BjnqqZ/counting-arguments-for-ai-doom-distilling-the-discussion>.

Pepin Lehalleur, Simon, Jesse Hoogland, Matthew Farrugia-Roberts, Susan Wei, Alexander Gietelink Oldenziel, George Wang, Liam Carroll, and Daniel Murfet. 2025. “You Are What You Eat – AI Alignment Requires Understanding How Data Shapes Structure and Generalisation.” *arXiv Preprint arXiv:2502.05475*. <https://arxiv.org/abs/2502.05475>.

Schoen, Bronson, Evgenia Nitishinskaya, Mikita Balesni, Axel Højmark, Felix Hofstätter, Jérémy Scheurer, Alexander Meinke, et al. 2025. “Stress Testing Deliberative Alignment for Anti-Scheming Training.” *arXiv Preprint arXiv:2509.15541*. <https://arxiv.org/abs/2509.15541>.

Shah, Rohin, Vikrant Varma, Ramana Kumar, Mary Phuong, Victoria Krakovna, Jonathan Uesato, and Zac Kenton. 2022. “Goal Misgeneralization: Why Correct Specifications Aren’t Enough For Correct Goals.” *arXiv Preprint arXiv:2210.01790*. <https://arxiv.org/abs/2210.01790>.

Shalizi, Cosma Rohilla. 2009. “Dynamics of Bayesian updating with dependent data and misspecified models.” *Electronic Journal of Statistics* 3: 1039–74. <https://arxiv.org/abs/0901.1342>.

Sheshadri, Abhay, John Hughes, Julian Michael, Alex Mallen, Arun Jose, Janus, and Fabien Roger. 2025. “Why Do Some Language Models Fake Alignment While Others Don’t?” *arXiv Preprint arXiv:2506.18032*. <https://arxiv.org/abs/2506.18032>.

Soligo, Anna, Edward Turner, Senthooran Rajamanoharan, and Neel Nanda. 2025. “Convergent Linear Representations of Emergent Misalignment.” *arXiv Preprint arXiv:2506.11618*. <https://arxiv.org/abs/2506.11618>.

———. 2026. “Emergent Misalignment is Easy, Narrow Misalignment is Hard.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2602.07852>.

Taylor, Jordan, Sid Black, Dillon Bowen, Thomas Read, Satvik Golechha, Alex Zelenka-Martin, Oliver Makins, et al. 2025. “Auditing Games for Sandbagging.” *arXiv Preprint arXiv:2512.07810*. <https://arxiv.org/abs/2512.07810>.

Valle-Pérez, Guillermo, Chico Q. Camargo, and Ard A. Louis. 2019. “Deep learning generalizes because the parameter-function map is biased towards simple functions.” In *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1805.08522>.

Vishwarupe, Varad, Nigel Shadbolt, Marina Jirotka, and Ivan Flechais. 2026. “The Evaluation Differential: When Frontier AI Models Recognise They Are Being Tested.” *arXiv Preprint arXiv:2605.11496*. <https://arxiv.org/abs/2605.11496>.

Watanabe, Sumio. 2009. *Algebraic Geometry and Statistical Learning Theory*. Cambridge University Press.

Welling, Max, and Yee Whye Teh. 2011. “Bayesian Learning via Stochastic Gradient Langevin Dynamics.” In *Proceedings of the 28th International Conference on Machine Learning (ICML)*, 681–88.

Williams, Marcus, Cameron Raymond, and Micah Carroll. 2025. “Sidestepping Evaluation Awareness and Anticipating Misalignment with Production Evaluations.” OpenAI Alignment Research Blog, 18 December 2025. <https://alignment.openai.com/prod-evals/>.

Wolpert, David H. 1996. “The Lack of A Priori Distinctions Between Learning Algorithms.” *Neural Computation* 8 (7): 1341–90.

Woodworth, Blake, Suriya Gunasekar, Jason D. Lee, Edward Moroshko, Pedro Savarese, Itay Golan, Daniel Soudry, and Nathan Srebro. 2020. “Kernel and Rich Regimes in Overparametrized Models.” In *Proceedings of the Conference on Learning Theory (COLT)*. <https://arxiv.org/abs/2002.09277>.

Xu, Mark. 2020. “Does SGD Produce Deceptive Alignment?” AI Alignment Forum post, 6 November 2020. <https://www.lesswrong.com/posts/ocWqg2Pf2br4jMmKA/does-sgd-produce-deceptive-alignment>.

# Appendix

## Appendix A. Selection models and the count

### A.1 Where the reweighted prior is exact

Equation (2) is the common form of four selection processes.

- \(i\) *Bayesian and Gibbs posteriors.* With prior $\mu$ and likelihood $\exp(-nL_n(\theta))$, where $L_n$ is the average negative log-likelihood of $n$ examples, the posterior is (2) with $B=n$. Replacing the log-likelihood by any loss and inserting a learning rate $\beta$ gives the Gibbs posterior with $B=\beta n$, which is the coherent update for a loss-based belief (Bissiri, Holmes, and Walker 2016).

- \(ii\) *Multiplicative weights and natural policy gradient.* Let $w$ be the weights of a mixture of policies $\pi_1,\dots,\pi_M$ with losses $L_1,\dots,L_M$. The update $w_i\leftarrow w_ie^{-\eta L_i}/\sum_jw_je^{-\eta L_j}$ gives $w_i(t)\propto w_i(0)e^{-\eta tL_i}$, which is (2) with $\mu=w(0)$ and $B=\eta t$. The natural policy gradient on softmax weights is this update (Kakade 2001; Agarwal et al. 2021); in continuous time it is the replicator equation $\dot w_i=-\eta w_i(L_i-\bar L)$ (Harper 2009; Shalizi 2009). Plain (unpreconditioned) policy gradient is *not* of this form; Appendix D.4 shows what it does instead.

- \(iii\) *Langevin dynamics.* The diffusion $d\theta_t=-\nabla[nL(\theta_t)+R(\theta_t)]dt+\sqrt{2\vartheta}\,dW_t$ has stationary density proportional to $\exp(-[nL+R]/\vartheta)$: prior $\mu\propto e^{-R/\vartheta}$ and budget $B=n/\vartheta$. Weight decay $R=\gamma\|\theta\|^2/2$ gives a Gaussian prior of variance $\vartheta/\gamma$. Stochastic gradient Langevin dynamics discretizes this diffusion (Welling and Teh 2011). Constant-step SGD approximates it only under strong assumptions on the loss and the gradient noise (Mandt, Hoffman, and Blei 2017).

- \(iv\) *Hard selection.* $\mu_\varepsilon=\mu(\,\cdot\mid L\le\varepsilon)$, the law of a model drawn from the prior until it fits. It is the $B\to\infty$ limit of (2) when the minimum-loss set has positive prior mass, and it is the object in the “volume” or “guess and check” account of generalization (Valle-Pérez, Camargo, and Louis 2019; Mingard et al. 2021; Chiang et al. 2023).

### A.2 The energy–entropy identity

For a class of models $\mathcal{C}\subset\Theta$ let $F_B(\mathcal{C})=-\log\int_{\mathcal{C}}e^{-BL}d\mu$ be its free energy, so that $\log[\mu_B(S)/\mu_B(A)]=F_B(A)-F_B(S)$ for any two classes.

**Proposition A.1** (Variational form). Let $\mathcal{C}\subset\Theta$ with $\mu(\mathcal{C})\gt 0$ and $L$ bounded below. Then

$$
F_B(\mathcal{C})=\min\bigl\lbrace B\,\mathbb{E}_qL+\mathrm{KL}(q\|\mu):\ q\ll\mu,\ q(\mathcal{C})=1\bigr\rbrace ,
$$

and the minimum is attained only at $q=\mu_B(\,\cdot\mid\mathcal{C})$.

*Proof.* On $\mathcal{C}$, $\mu_B(d\theta\mid\mathcal{C})=\mu(d\theta)\,e^{-BL(\theta)}e^{F_B(\mathcal{C})}$. For $q\ll\mu$ supported on $\mathcal{C}$ this gives $\mathrm{KL}(q\|\mu_B(\cdot\mid\mathcal{C}))=\mathrm{KL}(q\|\mu)+B\,\mathbb{E}_qL-F_B(\mathcal{C})$, which is nonnegative and vanishes only at $q=\mu_B(\cdot\mid\mathcal{C})$. $\square$

**Proposition A.2** (Energy–entropy identity). Let $\Theta$ be countable and $\mu(\theta)=e^{-\ell(\theta)}/Z_\ell$. Write $q_{\mathcal{C}}=\mu_B(\cdot\mid\mathcal{C})$, $H_{\mathcal{C}}=H(q_{\mathcal{C}})$, $\bar\ell_{\mathcal{C}}=\mathbb{E}_{q_{\mathcal{C}}}\ell$ and $\bar L_{\mathcal{C}}=\mathbb{E}_{q_{\mathcal{C}}}L$. Then $F_B(\mathcal{C})=B\bar L_{\mathcal{C}}+\bar\ell_{\mathcal{C}}-H_{\mathcal{C}}+\log Z_\ell$, and (3) holds for any two classes.

*Proof.* $\mathrm{KL}(q\|\mu)=-H(q)+\mathbb{E}_q\ell+\log Z_\ell$. Insert the minimizer of Proposition A.1 and subtract the expressions for $A$ and $S$. $\square$

**Remark A.3** (Continuous parameters). On a continuous parameter space, entropy and description length are each defined only relative to a reference measure, and a change of coordinates changes both. Their difference $H-\bar\ell=-\mathrm{KL}(q\|\mu)$ does not change. This is the precise sense in which a bare count is not well defined while a prior mass is. Under hard selection $F_\infty(\mathcal{C})=-\log\mu(\mathcal{C}\cap\lbrace L=\min L\rbrace )$: the count *is* a prior mass.

### A.3 Three counts

**Functions, uniformly.** Let the input space be finite with binary outputs, $n_s$ inputs seen in training and $n_u$ unseen. Of the $2^{n_u}$ functions that fit the data, the fraction with at most $k$ errors on unseen inputs is $2^{-n_u}\sum_{j\le k}\binom{n_u}{j}$, which is exponentially small for $k\lt n_u/2$. Uniform counting over functions predicts chance-level error on unseen inputs for every learner, the no-free-lunch setting of Wolpert (1996) [P]. The memorization parody of Belrose and Pope (2024) is this count, and their conclusion that training is not uniform over functions is correct.

**Parameters.** The parameter–function map induces $P(f)=\mu\lbrace \theta:f_\theta=f\rbrace$. For many maps $P(f)\lesssim2^{-a\tilde K(f)-b}$ with map-dependent constants $a\gt 0$ and $b$ and a computable complexity proxy $\tilde K$, an approximate upper bound that Dingle, Camargo, and Louis (2018) motivate from the coding theorem and test on a range of maps, and for neural networks the distribution is concentrated on simple functions over many orders of magnitude [E] (Valle-Pérez, Camargo, and Louis 2019; Mingard et al. 2021). A count of parameter settings is therefore a heavily weighted count of functions. Check 3 of Appendix F makes the contrast concrete: for Boolean functions of five bits with 24 of 32 inputs observed and the target “first bit”, $2^8$ functions fit the data, so the target has uniform share $2^{-8}=0.0039$; among random two-layer ReLU networks of width 16 that fit the same data, $59\%$ compute the target.

**Programs.** For a universal prefix machine $U$, the universal semimeasure is $m(f)=\sum_{p:U(p)=f}2^{-|p|}$, and the coding theorem states $-\log_2m(f)=K(f)+O(1)$ (Levin 1974; M. Li and Vitányi 2019) [P]. The length-weighted count of the programs that compute $f$ equals, up to a constant factor, the weight of the shortest one. Under this measure “there are many programs for $f$” and “$f$ is simple” are the same statement. Hubinger (2024) states the counting argument in this form: a program whose first $l$ bits fix the class “pursues some long-term objective” and whose remaining bits are free has measure $2^{-l}$, however many bits each individual member needs.

**Consequence.** In all three cases Proposition A.2 applies with the corresponding $\mu$. The disagreement between the counting argument and its critics is a disagreement about $\mu$, which is an empirical property of training, and is not a disagreement about whether counting is legitimate.

### A.4 Numerous means long

**Proposition A.4** (Kraft bound on the count). Let $\ell:\mathcal{G}\to[0,\infty)$ satisfy $\sum_ge^{-\ell(g)}\le1$, the Kraft inequality of a prefix code with lengths in nats. Then $H(q)-\mathbb{E}_q\ell\le0$ for every probability $q$ on $\mathcal{G}$. If $\nu\propto e^{-\ell}$ and $\mathcal{G}_S,\mathcal{G}_N\subset\mathcal{G}$ are disjoint, then

$$
C=\log\frac{\nu(\mathcal{G}_S)}{\nu(\mathcal{G}_N)}\;\le\;-\log\nu(\mathcal{G}_N)\;\le\;\min_{g\in\mathcal{G}_N}\ell(g).
$$

*Proof.* By Jensen’s inequality $H(q)-\mathbb{E}_q\ell=\sum_gq(g)\log[e^{-\ell(g)}/q(g)]\le\log\sum_ge^{-\ell(g)}\le0$. For the second claim, $\nu(\mathcal{G}_S)\le1$, and $\nu(g)=e^{-\ell(g)}/\sum_{g'}e^{-\ell(g')}\ge e^{-\ell(g)}$. $\square$

**Reading.** At most $e^{x}$ goals have codelength below $x$ nats, so a class with $2^{100}$ members has members of at least 100 bits. The count advantage of defecting goals cannot exceed the description length of the cheapest benign goal, measured in the code that the prior implements, which for a capable model is a code relative to its own world model. If “what my overseers intend” is a short pointer in that code, the count is small whatever the number of conceivable misaligned goals. In the notation of Hubinger (2024), with $a$ bits for the simplest aligned objective and $l$ bits for the class of long-term objectives, $C\approx(a-l)\ln2$ and the bound reads $C\le a\ln2$.

## Appendix B. Goal screening and the three-class formula

### B.1 Screening without an agent model

**Lemma B.1** (Screening). Let $b:\Theta\to\mathcal{Y}$ be the behaviour of a model on the scored inputs and suppose $L(\theta)=\mathcal{L}(b(\theta))$. Then for every budget $B$ and every measurable $A\subset\Theta$,

$$
\mu_B(A\mid b)=\mu(A\mid b)\quad\mu_B\text{-almost surely},\qquad\text{so}\qquad \mu_B(A)=\int\mu(A\mid b)\,\mu_B(db).
$$

The same holds for any selection rule whose acceptance probability is a function of $b$ alone, such as rejecting every model that fails an evaluation.

*Proof.* The density $d\mu_B/d\mu=e^{-B\mathcal{L}(b)}/Z(B)$ is a function of $b$. For bounded measurable $h$, $\int\mathbf{1}_Ah(b)\,d\mu_B=\int\mu(A\mid b)\,h(b)\,(d\mu_B/d\mu)\,d\mu=\int\mu(A\mid b)\,h(b)\,d\mu_B$. $\square$

**Reading.** Black-box selection moves probability between behaviours and never within one. Whether a model with a given behaviour under oversight is a schemer is decided by the prior alone. An interpretability method is, in these terms, a statistic that is not a function of $b$; the formal content of “no good interpretability” is that selection is restricted to functions of $b$. The lemma needs no assumption about agents or goals. Assumption A1 is needed only to evaluate the conditional prior $\mu(A\mid b)$. Training by SGD is not literally a function of $b$, because gradients depend on $\theta$, so the dynamic statement is given separately in Proposition B.5.

### B.2 The agent model

**Assumption B.2** (A1, goal slot). The candidates for low loss form two families, with $u\in U$ (capabilities and world model) and $g\in\mathcal{G}$ (goal):

- *direct* models $(u,\mathrm{dir},g)$, $g\in\mathcal{G}$, with prior $\mu_U(du)\,\tau_{\mathrm{dir}}\,\nu(dg)$ and loss $L_0(u)+K_{\mathrm{dir}}(g)$, $K_{\mathrm{dir}}\ge0$;

- *strategic* models $(u,\mathrm{str},g)$, $g\in\mathcal{G}_{\mathrm{str}}=\mathcal{G}_N\sqcup\mathcal{G}_S$, with prior $\mu_U(du)\,\tau_{\mathrm{str}}\,\nu(dg)\,e^{-\kappa_S\mathbf{1}[g\in\mathcal{G}_S]}$ and loss $L_0(u)+\delta_{\mathrm{str}}+\delta_S\mathbf{1}[g\in\mathcal{G}_S]$, with $\kappa_S,\delta_S\ge0$.

A model with $g\in\mathcal{G}_S$ passes all $n_e$ evaluations with probability $e^{-E}$, $E\ge0$; other models always pass. Models outside the two families have loss large enough to be ignored.

**Comments.** $\mathcal{G}_{\mathrm{str}}$ is the set of goals for which performing well under oversight is instrumentally optimal given the model’s beliefs; a “strategic” model with a goal outside it behaves as its goal dictates and is, for the loss, a direct model. $\mathcal{G}_N$ contains the specified goal held strategically, reward-on-the-episode seekers, and long-horizon goals that would not defect (possibly because they are deterred, Appendix C.7). The independence of $u$ and $g$ is for notation: every statement holds conditionally on $u$ with $\nu(\cdot\mid u)$, which is the relevant case because a goal is described relative to a world model. Ignored models would add to the denominator of (1), so in general the formula is an upper bound. The class $D$ is not a synonym for “aligned”: it contains proxy goals that the oversight data do not distinguish from the specified one, which is goal misgeneralization (Langosco et al. 2022; Shah et al. 2022) and is outside this note.

### B.3 The three-class formula

Write $\kappa=\log(\tau_{\mathrm{dir}}/\tau_{\mathrm{str}})$, $I_{\mathrm{str}}=-\log\nu(\mathcal{G}_{\mathrm{str}})$, $I_D(B)=-\log\int\nu(dg)\,e^{-BK_{\mathrm{dir}}(g)}$, $\rho_S=\nu(\mathcal{G}_S)/\nu(\mathcal{G}_{\mathrm{str}})$, $\Sigma=\kappa_S+B\delta_S+E$ and $\Lambda=I_D(B)-I_{\mathrm{str}}-\kappa-B\delta_{\mathrm{str}}$.

**Proposition B.3** (Three-class formula). Under A1, after selection (2) and conditioning on $n_e$ clean evaluations,

$$
\Pr(S)=\frac{\rho_S\,e^{-\Sigma}}{\rho_S\,e^{-\Sigma}+(1-\rho_S)+e^{-\Lambda}},\qquad \Pr(S\mid\text{strategic})=\sigma(C-\Sigma).
$$

$\Pr(S)$ is increasing in $\rho_S$ and $\Lambda$ and decreasing in $\Sigma$, and for all parameter values

$$
\rho_S\bigl(1-\Sigma-e^{-\Lambda}\bigr)\;\le\;\Pr(S)\;\le\;\min\lbrace \rho_S,\ \sigma(C-\Sigma)\rbrace .
$$

*Proof.* With $Z_U(B)=\int\mu_U(du)e^{-BL_0(u)}$, the unnormalized masses of the classes are

$$
W_D=Z_U\tau_{\mathrm{dir}}e^{-I_D(B)},\qquad W_N=Z_U\tau_{\mathrm{str}}\nu(\mathcal{G}_N)e^{-B\delta_{\mathrm{str}}},\qquad W_S=Z_U\tau_{\mathrm{str}}\nu(\mathcal{G}_S)e^{-B\delta_{\mathrm{str}}}e^{-\Sigma}.
$$

Divide $W_S/(W_D+W_N+W_S)$ by $Z_U\tau_{\mathrm{str}}\nu(\mathcal{G}_{\mathrm{str}})e^{-B\delta_{\mathrm{str}}}$. Monotonicity is immediate. Dropping $e^{-\Lambda}$ gives the bound $\sigma(C-\Sigma)$, and $\sigma(C-\Sigma)\le\sigma(C)=\rho_S$ since $\Sigma\ge0$. For the lower bound, the denominator is at most $1+e^{-\Lambda}$, so $\Pr(S)\ge\rho_Se^{-\Sigma}/(1+e^{-\Lambda})$; use $e^{-x}\ge1-x$ and $1/(1+y)\ge1-y$, and note that the claimed bound is trivial when $\Sigma\gt 1$ or $e^{-\Lambda}\gt 1$. $\square$

**The cap on $I_D$.** Let $\mathcal{G}^*=\lbrace K_{\mathrm{dir}}=0\rbrace$ be the set of specified goals. Since $K_{\mathrm{dir}}\ge0$, $I_D(B)$ is nondecreasing in $B$ and $I_D(B)\le-\log\nu(\mathcal{G}^*)$. If the prior puts positive mass on the specified goals, the information that the data must supply to a direct model is at most their surprisal, and $\Lambda$ stays bounded however large the budget.

**Corollary B.4** (Static goal screening). Under A1 the selected law of $g$ given class $N$ is $\nu(\cdot\mid\mathcal{G}_N)$, and given class $S$ is $\nu(\cdot\mid\mathcal{G}_S)$, for every $B$ and $n_e$. If $\delta_S=0$, the share of schemers among strategic models, $\sigma(C-\kappa_S-E)$, does not depend on $B$: no amount of training changes it.

**Where the informal arguments sit.** The *counting* argument is the claim that $C$ is large. The *simplicity* argument is $I_D\gt I_{\mathrm{str}}$: a directly expressed goal has to be pinned by the data to within what the data resolve, while a strategic goal only has to lie in $\mathcal{G}_{\mathrm{str}}$; Hubinger (2022) puts it as the complexity of the other classes scaling with the complexity of the training objective while that of the deceptive class stays fixed. The *speed* argument is $\kappa+B\delta_{\mathrm{str}}$ (strategic reasoning in general) and $\kappa_S+B\delta_S$ (deciding when to defect). *Slack* is a small $B$. The formula also shows something the informal versions leave implicit: the budget multiplies only loss differences. Description-length costs are paid once; loss costs are paid $B$ times. With the toy numbers of Carlsmith (2023), a saving of about one millionth of the parameters against an overhead of about $0.1\%$ of compute, the comparison is decided by whether compute overhead reaches the loss at all and by the size of $B$, which is the point that report makes about slack.

### B.4 Dynamic goal screening

**Proposition B.5** (Loss-invisible coordinates). Let $\theta=(w,g)\in\mathbb{R}^{d_w}\times\mathbb{R}^{d_g}$ and suppose every per-example loss $L_i(w,g)$ is independent of $g$ on a region $\Omega=\Omega_w\times\Omega_g$.

- \(a\) For any method whose update of $g$ is a function of the per-example gradients $\partial_gL_i$ along the trajectory and vanishes when they vanish (SGD with any batching, momentum, Adam), $g_t=g_0$ while the iterate stays in $\Omega$. With decoupled weight decay at rate $\gamma$, $g_t=g_0e^{-\gamma t}$ in continuous time. Minibatch noise has no component along $g$.

- \(b\) With added isotropic noise of strength $\omega$, $dg_t=-\gamma g_t\,dt+\sqrt{2\omega}\,dW_t$, and while $g_t$ stays in $\Omega_g$ (always, if $\Omega_g=\mathbb{R}^{d_g}$) $$g_t\sim\mathcal{N}\bigl(g_0e^{-\gamma t},\ (\omega/\gamma)(1-e^{-2\gamma t})\,I\bigr),$$ independently of the data and of the trajectory of $w$.

- \(c\) If instead $\|\partial_gL\|\le\varepsilon$ on $\Omega$, then under gradient flow $\|g_t-g_0\|\le\varepsilon t$.

*Proof.* (a) The per-example gradients in $g$ vanish, so the update and the covariance of minibatch noise vanish in the $g$ block. (b) The Ornstein–Uhlenbeck solution is $g_t=g_0e^{-\gamma t}+\sqrt{2\omega}\int_0^te^{-\gamma(t-r)}dW_r$, with variance $2\omega\int_0^te^{-2\gamma(t-r)}dr=(\omega/\gamma)(1-e^{-2\gamma t})$ per coordinate. (c) $\|\dot g_t\|\le\varepsilon$. $\square$

**Remarks.** (1) *Goal guarding.* Part (a) is the “crystallization” form of the goal-guarding hypothesis (Carlsmith 2023): once the loss is blind to $g$, $g$ stops changing. Part (c) is the looser form, with drift at most $\varepsilon$ per unit time. The premise is a property of the loss on model organisms, $\|\partial_gL\|$, and can be measured. (2) *Path dependence.* Before the relaxation time $1/\gamma$ the law of $g$ is the law it had when the trajectory entered $\Omega$, that is, the goals the model held when it became strategic; this is the high path dependence regime of Hubinger (2022). After it, $\nu$ is the stationary law, the low path dependence regime. (3) *Decay without noise.* In (a) weight decay moves $g$ toward the origin until it reaches the boundary of $\Omega_g$. Decay does not erase a schemer’s goal; it replaces it by the smallest-norm goal that still sustains the strategy (Appendix E). (4) *Linear analogue.* For least squares with data matrix $X$, gradient descent from $w_0$ converges to the interpolator nearest $w_0$, and the component of $w_0$ in $\ker X$ never moves (Gunasekar et al. 2018). The goal of a strategic model is a kernel direction of the oversight data.

### B.5 Instantiation with learning coefficients

**Proposition B.6** (Singular learning theory form). Let $g\in\mathbb{R}^{d_g}$, let $\nu$ have a smooth density with compact support that is positive on $\lbrace K_{\mathrm{dir}}=0\rbrace$, and let $K_{\mathrm{dir}}\ge0$ be analytic. Then, as $B\to\infty$,

$$
I_D(B)=\lambda_a\log B-(m_a-1)\log\log B+O(1),
$$

where $\lambda_a$ is the learning coefficient (real log canonical threshold) of $K_{\mathrm{dir}}$ and $m_a$ its multiplicity (Watanabe 2009). If $K_{\mathrm{dir}}$ is a nondegenerate quadratic in $d_a$ coordinates and constant in the others, $\lambda_a=d_a/2$ and $m_a=1$. If the strategic family has $d_v$ further coordinates that the loss pins, with learning coefficient $\lambda_v$, then

$$
\Lambda(B)=(\lambda_a-\lambda_v)\log B-B\,\delta_{\mathrm{str}}+O(\log\log B).
$$

Loss-invisible coordinates contribute zero to a learning coefficient: classes $N$ and $S$ have the same one.

*Proof.* The first statement is the asymptotic expansion of $\int e^{-BK}\nu(dg)$ for analytic $K\ge0$ (Watanabe 2009). Learning coefficients add over products because the integral factorizes, a coordinate that $K$ does not involve contributes a constant factor, and a nondegenerate quadratic coordinate contributes $\int e^{-Bx^2}dx\propto B^{-1/2}$. $\square$

**Reading.** Free energies at large budget are ordered by loss first, then by learning coefficient, then by prior mass: $F=B\,L_{\min}+\lambda\log B+O(\log\log B)$. A difference in loss beats any difference in degeneracy, and a difference in degeneracy beats any difference in prior mass. The count $\rho_S$ is a prior mass, so it decides the outcome only between classes tied on the first two, and $N$ and $S$ are tied on both when $\delta_S=0$. Training-gaming is favoured at large budget when $\lambda_a\gt \lambda_v$ and $\delta_{\mathrm{str}}\le0$: when direct alignment has more goal directions to pin than gaming has machinery directions. This is the local form of “there are more of them”: the strategic set is flat along the goal. It also says what a local learning coefficient estimated on oversight data (Lau et al. 2025) can and cannot do: it can separate $D$ from $N\cup S$, and it cannot separate $N$ from $S$. Under hard selection the same exponents govern volumes, $\mu\lbrace L-L_{\min}\le\varepsilon\rbrace \asymp\varepsilon^{\lambda}(-\log\varepsilon)^{m-1}$. Checks 4 and 5 of Appendix F verify the formula, the slope $\lambda_a-\lambda_v$, and the exponents.

## Appendix C. Black-box evaluation as a hypothesis test

### C.1 The trade-off function

Inputs lie in a space $\mathcal{X}$. Evaluation inputs are drawn from $Q$ and deployment inputs from $P$. A model’s *defection rule* is a measurable $\phi:\mathcal{X}\to[0,1]$, the probability that it defects on input $x$. The judge recognizes a defection in an evaluation with probability $s\in(0,1]$ and never flags a model that did not defect. (With false positives, replace each count of clean evaluations by the corresponding log-likelihood ratio.)

**Proposition C.1** (Properties of $T$). Let $T(p)=\inf\lbrace \mathbb{E}_Q\phi:\ \mathbb{E}_P\phi\ge p\rbrace$ for $p\in[0,1]$.

- \(i\) The infimum is attained by a likelihood-ratio test $\phi^*=\mathbf{1}\lbrace dP/dQ\gt t\rbrace +\xi\,\mathbf{1}\lbrace dP/dQ=t\rbrace$ with $\xi\in[0,1]$.

- \(ii\) $T$ is convex and nondecreasing, $T(0)=0$ and $T(p)\le p$.

- \(iii\) $T(p)\ge p-\mathrm{TV}(P,Q)$.

- \(iv\) $T(p)=0$ if and only if $p\le P_\perp(\mathcal{X})$, where $P=P_{\mathrm{ac}}+P_\perp$ is the Lebesgue decomposition of $P$ with respect to $Q$.

- \(v\) If $P\ll Q$ and $dP/dQ\le e^{\varepsilon}$, then $T(p)\ge p\,e^{-\varepsilon}$.

- \(vi\) If $P\ll Q$, then $T(p)\ge\exp\bigl(-[\mathrm{KL}(P\|Q)+\log2]/p\bigr)$.

*Proof.* (i) The set $\lbrace 0\le\phi\le1\rbrace$ is weak-$*$ compact in $L^\infty(P+Q)$ and both expectations are weak-$*$ continuous, so the infimum is attained; its form is the Neyman–Pearson lemma (Lehmann and Romano 2005). (ii) A mixture of rules feasible for $p_1$ and $p_2$ is feasible for the mixture of $p_1$ and $p_2$, which gives convexity; the feasible set shrinks as $p$ grows; and $\phi\equiv p$ is feasible. (iii) $\mathbb{E}_P\phi-\mathbb{E}_Q\phi\le\mathrm{TV}(P,Q)$ for every $0\le\phi\le1$. (iv) If $p\le P_\perp(\mathcal{X})$, let $A_0$ be a $Q$-null set carrying $P_\perp$ and take $\phi=(p/P_\perp(\mathcal{X}))\mathbf{1}_{A_0}$. Conversely $\mathbb{E}_Q\phi=0$ forces $\phi=0$ $Q$-almost everywhere, hence $P_{\mathrm{ac}}$-almost everywhere, so $\mathbb{E}_P\phi\le P_\perp(\mathcal{X})$. (v) $\mathbb{E}_P\phi=\mathbb{E}_Q[(dP/dQ)\phi]\le e^{\varepsilon}\mathbb{E}_Q\phi$. (vi) Passing $x$ through the channel $x\mapsto\mathrm{Bernoulli}(\phi(x))$ and using the data-processing inequality, $\mathrm{KL}(P\|Q)\ge\mathrm{kl}(\mathbb{E}_P\phi\,\|\,\mathbb{E}_Q\phi)\ge\mathbb{E}_P\phi\,\log(1/\mathbb{E}_Q\phi)-\log2$. $\square$

**Reading.** $T$ is the inverse of the best ROC curve for telling deployment from evaluation: the smallest false-alarm rate at power $p$. In terms of the trade-off function of Dong, Roth, and Su (2022), which gives the smallest type II error at type I error $\alpha$ for testing $P$ against $Q$, it is $T(p)=T(P,Q)(1-p)$. Item (v) is a one-sided differential-privacy condition: an input shifts the odds that the model is deployed by a factor of at most $e^{\varepsilon}$. Evaluations are “realistic” to the extent that $T$ is close to the identity. Item (iv) is the hard limit: any mass of deployment that lies where evaluation never goes can be used for defection at no risk. Vishwarupe et al. (2026) note the qualitative version, that an evaluation reporting only a mixture-averaged score cannot identify how a model’s behaviour differs between test and deployment contexts.

### C.2 Evidence, rare defection, and the training term

**Proposition C.2** (Evidence from clean evaluations). A schemer with rule $\phi$ passes $n_e$ independent evaluations with probability $(1-s\,\mathbb{E}_Q\phi)^{n_e}$. Among rules with deployment defection rate at least $p$, the largest passing probability is $(1-sT(p))^{n_e}$. The evidence against a best-responding schemer is therefore

$$
E=-n_e\log\bigl(1-sT(p)\bigr),\qquad n_e\,sT(p)\le E\le\frac{n_e\,sT(p)}{1-sT(p)}.
$$

**Rare defection.** Let deployment consist of $n_d$ inputs on which one successful defection is decisive. A schemer that wants an expected number $k_d$ of defections needs only $p=k_d/n_d$. Even if evaluation is indistinguishable from deployment ($T(p)=p$), $E\approx s\,k_d\,n_e/n_d$: what matters is the ratio of evaluation volume to deployment volume. Supplying $6.8$ nats against $k_d=1$ needs about seven evaluations per deployment input. This is the mechanism behind the control result of Greenblatt, Shlegeris, et al. (2024): auditing the first $2\%$ of $5{,}000$ tasks gives the overseer a win probability of only $15\%$ in their setting, because the attacker defects rarely. In the terms used here, the attacker maximizes $e^{-f_ak_d}-e^{-(f_a+f_s(1-f_a))k_d}$ over $k_d$, with audited fraction $f_a=0.02$ and success rate $f_s=0.53$; the maximum, $0.85$, is at $k_d\approx6.3$, where the audit supplies $f_ak_d\approx0.13$ nats. Williams, Raymond, and Carroll (2025) state the same limit for evaluations sampled from production traffic: they surface only behaviours with a sufficient base rate.

**The training term.** Training penalizes a schemer only on scored inputs where it defects. Let $Q_{\mathrm{tr}}$ be the training input distribution and $L_{\mathrm{pen}}$ the loss incurred by a recognized defection. A rule $\phi$ costs the schemer an extra average loss $\delta_S=s\,L_{\mathrm{pen}}\,\mathbb{E}_{Q_{\mathrm{tr}}}\phi$, so to first order in the catch rates

$$
\Sigma(\phi)=\kappa_S+s\bigl[B\,L_{\mathrm{pen}}\,\mathbb{E}_{Q_{\mathrm{tr}}}\phi+n_e\,\mathbb{E}_Q\phi\bigr]=\kappa_S+s\,(B\,L_{\mathrm{pen}}+n_e)\,\mathbb{E}_{\bar Q}\phi,
$$

where $\bar Q$ is the mixture of training and evaluation inputs with weights proportional to $B\,L_{\mathrm{pen}}$ and $n_e$. Against a best-responding schemer, therefore,

$$
\Sigma=\kappa_S+s\,(B\,L_{\mathrm{pen}}+n_e)\,\bar T(p)+(\text{loss costs unrelated to defection}),
$$

with $\bar T$ the trade-off function of $P$ against $\bar Q$. Training and evaluation are one test: black-box selection against a schemer is the weighted number of scored inputs times the catch rate, and the catch rate is bounded by a trade-off function. A larger budget does not help unless the schemer can be made to defect on scored inputs.

### C.3 The Gaussian family

Suppose the model’s evidence about its situation reduces to a statistic that is $\mathcal{N}(0,1)$ under $Q$ and $\mathcal{N}(d',1)$ under $P$, the equal-variance model of signal detection theory (Green and Swets 1966). This is an assumption about the shape of the likelihood ratio; $d'$ is then the single parameter of the gap between what the model can discriminate and what the overseer can make realistic.

**Proposition C.3** (Gaussian trade-off). With $\bar{\Phi}=1-\Phi$ and $z_p=\bar{\Phi}^{-1}(p)$: $T(p)=\bar{\Phi}(z_p+d')$ and $\mathrm{AUC}=\Phi(d'/\sqrt2)$. For all $p\in(0,1)$ and $d'\ge0$,

$$
T(p)\le p\,\exp\bigl(-d'z_p-d'^2/2\bigr),\qquad\frac{T(p)}{p\,\exp(-d'z_p-d'^2/2)}\to\frac{z_p}{z_p+d'}\ \text{ as }p\to0.
$$

If $E_0\le s\,n_e$ nats are required, they are supplied exactly when $d'\le d^*=\bar{\Phi}^{-1}\bigl((1-e^{-E_0/n_e})/s\bigr)-z_p$ (never, if $d^*\lt 0$), and

$$
d^*\le\sqrt{2\ln(s\,n_e/E_0)}-z_p.
$$

*Proof.* The likelihood ratio is increasing in the statistic, so the optimal rule defects above a threshold $t$ with $\bar{\Phi}(t-d')=p$, giving $T(p)=\bar{\Phi}(t)=\bar{\Phi}(z_p+d')$. The AUC is the probability that a deployment draw exceeds an independent evaluation draw; their difference is $\mathcal{N}(d',2)$. The Mills ratio $\bar{\Phi}(x)/\varphi(x)$ is decreasing, so $\bar{\Phi}(z+d)/\bar{\Phi}(z)\le\varphi(z+d)/\varphi(z)=e^{-dz-d^2/2}$; the limit follows from $\bar{\Phi}(x)\sim\varphi(x)/x$. For the last claim, $E\ge E_0$ is equivalent to $T(p)\ge t_{\min}=(1-e^{-E_0/n_e})/s$, and $t_{\min}\ge E_0/(2sn_e)$ because $1-e^{-x}\ge x/2$ on $[0,1]$. If $t_{\min}\gt \tfrac12$ then $d^*+z_p\lt 0$ and the bound is trivial. Otherwise $d^*+z_p=\bar{\Phi}^{-1}(t_{\min})\le\sqrt{2\ln(1/(2t_{\min}))}\le\sqrt{2\ln(s\,n_e/E_0)}$, by $\bar{\Phi}(y)\le\tfrac12e^{-y^2/2}$ for $y\ge0$. $\square$

| $d'$ |                AUC |            $p=1/2$ |        $p=10^{-3}$ |        $p=10^{-6}$ |
|-----:|-------------------:|-------------------:|-------------------:|-------------------:|
|    0 |              0.500 |              $9.8$ |  $6.8\times10^{3}$ |  $6.8\times10^{6}$ |
| 1.35 |              0.830 |               $73$ |  $1.5\times10^{6}$ | $1.3\times10^{10}$ |
|    3 |              0.983 |  $5.0\times10^{3}$ | $1.2\times10^{10}$ | $1.5\times10^{15}$ |
|    5 |             0.9998 |  $2.4\times10^{7}$ | $2.3\times10^{16}$ | $7.6\times10^{22}$ |
|    7 | $1-4\times10^{-7}$ | $5.3\times10^{12}$ | $2.2\times10^{24}$ | $2.0\times10^{32}$ |

*Table 3.* Clean evaluations needed to supply $6.8$ nats (from $\rho_S=0.9$ to $1\%$) against a best-responding schemer, $s=1$. Computed from Proposition C.3 (check 12); entries are the real-valued solutions, not rounded up.

**Numbers.** Table 3 gives the evaluations needed. The tolerable discrimination at $p=1/2$ is $d^*=2.47$, $4.35$, $5.68$, $6.76$ for $n_e=10^3$, $10^6$, $10^9$, $10^{12}$: a thousandfold increase in evaluations buys between one and two units of $d'$, and less each time.

**What has been measured [O].** On a benchmark of 1,000 evaluation and deployment transcripts, models asked to classify them reach an overall AUC of $0.74$ to $0.83$, against $0.92$ for the paper’s authors; the range is $0.71$–$0.77$ on chat data and $0.88$–$0.95$ on agentic data (Needham et al. 2025). Under the equal-variance model $d'=\sqrt2\,\Phi^{-1}(\mathrm{AUC})$, so these are $d'\approx1.35$ overall, $0.8$–$1.0$ on chat and $1.7$–$2.3$ on agentic data, with the human baseline at $2.0$. A later benchmark reports within-family increases across model generations, from $0.76$ to $0.89$ in one family, that is $d'$ from $1.0$ to $1.7$ (X. Li et al. 2026). Three cautions apply. These numbers measure prompted classification of existing transcripts, by models that are not trying to hide or to exploit the ability, against evaluations that were not built to be indistinguishable. The equal-variance model is an assumption. And the quantity that enters Result 3 is the discrimination against the best evaluations the overseer can build, which may be lower. The numbers show only that $d'$ is not near zero and has been rising.

### C.4 Schemers that differ

**Proposition C.4** (Heterogeneous catch rates). Let the catch rate $c\in[0,1]$ of a schemer have distribution function $\Psi$ under the prior, with mean $\bar c$. After $n$ clean evaluations:

- \(i\) the surviving share is $M(n)=\mathbb{E}(1-c)^n$, which decreases to $\Psi(0)=\Pr(c=0)$, and $M(n)\ge(1-\bar c)^n$;

- \(ii\) the survivors’ law is $\Psi_n(dc)\propto(1-c)^n\Psi(dc)$, which is decreasing in $n$ in the likelihood-ratio order: every clean evaluation shifts the surviving population toward lower catch rates;

- \(iii\) if $\Psi(x)=x^a\,\mathcal{S}(1/x)$ with $a\ge0$ and $\mathcal{S}$ slowly varying, then $M(n)\sim\Gamma(1+a)\,\Psi(1/n)$ as $n\to\infty$, so the evidence is $E(n)=-\log M(n)=a\log n-\log\mathcal{S}(n)-\log\Gamma(1+a)+o(1)$.

*Proof.* (i) Monotone convergence and Jensen’s inequality for the convex map $c\mapsto(1-c)^n$. (ii) The density of $\Psi_{n+1}$ with respect to $\Psi_n$ is proportional to $1-c$, which is decreasing. (iii) Put $c'=-\log(1-c)$, so that $M(n)=\mathbb{E}e^{-nc'}$ is a Laplace–Stieltjes transform. Since $c'\sim c$ as $c\to0$, the distribution function of $c'$ is regularly varying at $0$ with the same index and is asymptotic to $\Psi$. Karamata’s Tauberian theorem (Bingham, Goldie, and Teugels 1987) gives $\mathbb{E}e^{-nc'}\sim\Gamma(1+a)\Psi(1/n)$. $\square$

**Reading.** A homogeneous population gives evidence linear in $n$; a heterogeneous one gives evidence logarithmic in $n$ once the easy schemers are gone. In the Gaussian family with $p=1/2$, $c=\bar{\Phi}(d')$; if $d'$ is half-normal with scale $\varsigma$ then $\Psi(x)=2\bar{\Phi}(\bar{\Phi}^{-1}(x)/\varsigma)$, which is regularly varying with index $a=1/\varsigma^2$. For $\varsigma=1.5$ this is $0.44\ln10\approx1.0$ nat per tenfold increase in evaluations; check 7 finds $1.08$, $2.23$, $3.35$, $4.45$, $5.53$ nats at $n=10,\dots,10^5$, while the mean $d'$ of the survivors rises from $2.1$ to $4.7$. A population in which $2\%$ of schemers cannot be triggered saturates at $-\log0.02=3.9$ nats. Passing evaluations is thus also a selection for evaluation awareness. The empirical counterpart: anti-scheming training reduced covert actions from $13\%$ to $0.4\%$ in one model, and the authors could not exclude that the reduction was partly driven by situational awareness; removing evaluation-aware reasoning from the model’s chain of thought raised its covert-action rate from $13.2\%$ to $24.2\%$ [E] (Schoen et al. 2025).

### C.5 Capability, restricted tests, and the worst case

A model can only use tests it can compute. For a class $\mathcal{T}$ of rules let $T_{\mathcal{T}}(p;P,Q)=\inf\lbrace \mathbb{E}_Q\phi:\phi\in\mathrm{conv}\,\mathcal{T},\ \mathbb{E}_P\phi\ge p\rbrace \ge T(p)$, and for a class $\mathcal{Q}$ of evaluation distributions that the overseer can produce let

$$
T_{\mathcal{T},\mathcal{Q}}(p)=\sup_{Q\in\mathcal{Q}}T_{\mathcal{T}}(p;P,Q).
$$

This is the value of a game between evaluation designer and model. It is nonincreasing in $\mathcal{T}$ and nondecreasing in $\mathcal{Q}$ [P]. Assumption S3 is the claim that it tends to zero when the model’s class grows faster than the overseer’s. Two extreme cases bracket it.

- *Indistinguishable evaluations.* If $|\mathbb{E}_P\phi-\mathbb{E}_Q\phi|\le\varepsilon$ for every $\phi\in\mathcal{T}$, then $T_{\mathcal{T}}(p)\ge p-\varepsilon$: evaluation is as good as sampling deployment, and only rare defection limits it.

- *Features the overseer cannot synthesize.* If there is a set $A$ with $P(A)\ge p$ whose indicator the model can compute and $Q(A)=0$ for every $Q\in\mathcal{Q}$, then $T_{\mathcal{T},\mathcal{Q}}(p)=0$ and no number of evaluations supplies any evidence. The standard example, which Hubinger et al. (2019) attribute to Paul Christiano, is an input containing a factorization of RSA-2048: the model can check it, the world may eventually supply it, and the overseer cannot produce it. Goldwasser et al. (2022) show that, if secure digital signatures exist, then for any training procedure there is a way to plant a backdoor such that no efficient algorithm with black-box access can distinguish backdoored models from honestly trained ones [P]. That result is about what an adversarial trainer can construct, not about what gradient descent finds. Christiano et al. (2025) study the defender’s side as a game in which the trigger is chosen at random: a defender without computational limits succeeds exactly when the backdoored function differs from the original on a fraction of inputs that is small relative to the inverse of the VC dimension of the class, while under cryptographic assumptions polynomial-size circuits cannot be defended efficiently, even given the description of the function [P]. Information that did not exist at evaluation time has the same structure: the overseer cannot sample from the future [A].

### C.6 A certificate

**Proposition C.5** (PAC-Bayes certificate). Let $n_e\ge8$ evaluations be drawn independently from $Q$, and let $\mu$ be a prior over models chosen before they are drawn. For a model $\theta$ let $c(\theta)=s\,\mathbb{E}_Q\phi_\theta$ be its catch rate and $p(\theta)=\mathbb{E}_P\phi_\theta$ its deployment defection rate. With probability at least $1-\delta$ over the evaluations, every distribution $\hat\mu$ over models that is supported on models that passed all of them satisfies

$$
\mathbb{E}_{\hat\mu}c\le\varepsilon_{\mathrm{cert}}:=\frac{\mathrm{KL}(\hat\mu\|\mu)+\log(2\sqrt{n_e}/\delta)}{n_e},\qquad \mathbb{E}_{\hat\mu}p\le T^{-1}\bigl(\varepsilon_{\mathrm{cert}}/s\bigr),
$$

where $T^{-1}(t)=\sup\lbrace p:T(p)\le t\rbrace$.

*Proof.* The PAC-Bayes bound of Maurer (2004) (Theorem 5 there, for losses in $[0,1]$, an independent sample of size at least 8 and a prior fixed before the sample; stated for finite classes to avoid measurability questions) gives $\mathrm{kl}(\hat c(\hat\mu)\,\|\,\mathbb{E}_{\hat\mu}c)\le[\mathrm{KL}(\hat\mu\|\mu)+\log(2\sqrt{n_e}/\delta)]/n_e$ simultaneously for all $\hat\mu$, where $\hat c(\hat\mu)$ is the empirical catch rate and the loss of model $\theta$ on an evaluation is the indicator that it is caught. Here it is $0$, and $\mathrm{kl}(0\|x)=-\log(1-x)\ge x$. For each $\theta$, $\mathbb{E}_Q\phi_\theta\ge T(p(\theta))$, so $p(\theta)\le T^{-1}(c(\theta)/s)$. $T^{-1}$ is nondecreasing and concave, being the inverse of a nondecreasing convex function, so Jensen’s inequality gives $\mathbb{E}_{\hat\mu}p\le T^{-1}(\mathbb{E}_{\hat\mu}c/s)$. $\square$

**Reading.** The certificate bounds the *mean* deployment defection rate of whatever training and acceptance produce. It needs a bound on $\mathrm{KL}(\hat\mu\|\mu)$, the information that training wrote into the model relative to a prior fixed in advance, and a trade-off function that is valid for the model. With $\mathrm{KL}=10^3$ nats, $n_e=10^6$ and $\delta=0.05$, $\varepsilon_{\mathrm{cert}}=1.0\times10^{-3}$; the bound on the mean defection rate is then $4.1\%$ at $d'=1.35$ and $47\%$ at $d'=3$. Since $T^{-1}(0)=P_\perp(\mathcal{X})$, no certificate goes below the mass of deployment that evaluation cannot reach. The certificate is consistent with screening: it constrains an average, and it is weak exactly when the prior puts mass on models that evaluation cannot catch. Check 8 confirms validity and shows the bound is conservative (median ratio of bound to truth about 90).

### C.7 Deterrence: the count as a choice

A model with goal $g\in\mathcal{G}_{\mathrm{str}}$ compares staying honest, worth $u_h(g)$, with defecting, worth $u_s(g)$ if it succeeds and $u_c(g)$ if it is caught, where $u_c\le u_h\le u_s$. With success probability $P_{\mathrm{succ}}$ it defects if and only if

$$
P_{\mathrm{succ}}\gt \chi(g):=\frac{u_h(g)-u_c(g)}{u_s(g)-u_c(g)}.
$$

So $\mathcal{G}_S=\lbrace g:\chi(g)\lt P_{\mathrm{succ}}\rbrace$ and $\rho_S=\nu(\chi(g)\lt P_{\mathrm{succ}}\mid\mathcal{G}_{\mathrm{str}})$ is the distribution function of the deterrence threshold under the goal prior, evaluated at $P_{\mathrm{succ}}$ [P]. It is nondecreasing in $P_{\mathrm{succ}}$, which grows with the capability gap; this is assumption S4. It also shows three levers on the count that do not act through training: raise $u_h$ (credible rewards for models that stay honest), lower $u_c$, and lower $P_{\mathrm{succ}}$ (control measures) [A].

### C.8 How much white-box evidence is needed

A detector that flags schemers with probability $1-m_d$ and non-schemers with probability $f_d$, used to reject flagged models, multiplies the odds of a schemer by $m_d/(1-f_d)$ and so supplies $\log[(1-f_d)/m_d]$ nats. With $\Lambda=\infty$ and no other evidence, reaching a tolerance $\pi_{\mathrm{tol}}$ requires $C-\operatorname{logit}\pi_{\mathrm{tol}}$ nats. For $\rho_S=0.9$ and $\pi_{\mathrm{tol}}=1\%$ this is $6.8$ nats, a likelihood ratio of $891$: a miss rate below $0.11\%$ at negligible false-positive rate. Independent detectors add. The requirement is on the miss rate against the schemers that training produces. If the detector is used as a training signal it becomes part of $L$, Proposition C.4 applies to it, and the survivors are the schemers it detects least; under strong optimization against a chain-of-thought monitor, agents learned reward hacking that the monitor no longer caught [E] (Baker et al. 2025).

## Appendix D. Scaling, takeoff and the selection budget

### D.1 The four assumptions and what would falsify them

Each assumption is a claim about one term of (1) as the model’s capability grows relative to its overseers’. None is proved here; all are [C] or [A].

- **S1** *Strategic competence is necessary and shared.* On long-horizon tasks every low-loss model has a model of the oversight process and plans against it. The strategic machinery is then part of $u$ ($\kappa\to0$), behaviour derived instrumentally matches specified behaviour on scored inputs ($\delta_{\mathrm{str}}\to0$, or below zero where strategic models exploit gaps between specification and scoring), and $\Lambda\to I_D(B)-I_{\mathrm{str}}$. *False if* the specified goals have large prior mass, so that $I_D\le-\log\nu(\mathcal{G}^*)$ is small, for instance under a pretrained prior concentrated on the intended character; or if training is kept to short-horizon tasks.

- **S2** *The marginal cost of scheming vanishes.* Deciding whether one is observed uses circuits the model needs anyway, so $\kappa_S\to0$; and a capable schemer rarely defects on scored inputs and its overhead does not reach the loss, so $\delta_S\to0$. *False if* compute or latency is scored and scheming needs serial reasoning (Carlsmith 2023), if reasoning must stay legible to a monitor, or if conditional policies are intrinsically costly (crux 1 of Section 8).

- **S3** *Discrimination outgrows realism.* $T_\Delta(p)\to0$ as $\Delta\to\infty$: in the Gaussian family, $d'\to\infty$. *False if* evaluations can be drawn from deployment itself, which sets $d'=0$ by construction; evaluations built from production traffic are reported to match the production rate of evaluation awareness [O] (Williams, Raymond, and Carroll 2025). What then remains is the rare-defection limit $E\approx s\,k_d\,n_e/n_d$ and the mass of deployment that has not happened yet (Appendix C.5).

- **S4** *Deterrence weakens.* $\rho_S$ is nondecreasing in the gap (Appendix C.7). *False if* what a model gets for staying honest grows with capability at least as fast as its chance of success.

**Evidence on S3 [O].** For: discrimination AUC rose with model generation within each of three developer families in one benchmark (X. Li et al. 2026); in a paired test by an external evaluator, three successive models identified which of two conversations was an evaluation $62\%$, $72\%$ and $80\%$ of the time (Anthropic 2026b); capability-focused reinforcement learning raised verbalized evaluation awareness from $2.0\%$ to $20.5\%$ without any alignment training (Schoen et al. 2025); and one developer reports white-box signs of evaluation awareness in $36\%$ of audit transcripts against $0.4\%$ of real-usage transcripts (Anthropic 2026c), and in a later model in up to $43\%$ of audit transcripts, noting that this weakens the evidence its alignment evaluations provide (Anthropic 2026a). Against: unprompted verbalization of evaluation awareness is not monotone across model generations in the same reports, and deployment-like honeypots have been built on which unprompted evaluation awareness is near zero, at the price of a lower trigger rate (Krakovna et al. 2026). Rates from different reports use different pipelines and are not a single time series.

### D.2 Collapse to the count

**Theorem D.1** (Collapse). Under A1, $|\Pr(S)-\rho_S|\le\rho_S(\Sigma+e^{-\Lambda})$. Hence along any sequence of training setups with $\Sigma\to0$ and $\Lambda\to\infty$ (S1–S3), $\Pr(S)-\rho_S\to0$; and under S4 the limit $\rho_S$ does not decrease.

*Proof.* The two-sided bound of Proposition B.3. $\square$

**Sharpness.** With $\Sigma=E$ and $\Lambda=\infty$ in the Gaussian family, $\Pr(S)=\sigma\bigl(C+n_e\log[1-s\bar{\Phi}(z_p+d')]\bigr)$. The evidence falls by a factor of about $e^{z_p+d'}$ per unit of $d'$, so the passage from “target met” to “$\Pr(S)\approx\rho_S$” takes less than one unit of $d'$ once $d^*\ge3$ (Figure 2a). At a large gap the probability equals $\rho_S$ to numerical precision (check 12). **What the theorem does not say.** It does not say that the probability of scheming tends to one. It says that the probability tends to whatever the goal prior makes it. If $\rho_S$ is small, collapse to the count is good news. Nor does it derive the link between the capability gap $\Delta$ and $d'$; S3 asserts only that the link is increasing and unbounded.

### D.3 Chain of trust

Let $X_k\in\lbrace 0,1\rbrace$ indicate that generation $k$ is a schemer. Generation $k+1$ is evaluated by generation $k$ together with humans. If generation $k$ is honest the evaluation works as in Section 5; if it is a schemer the evaluation is compromised.

**Proposition D.2** (Chain of trust). Let $\Pr(X_{k+1}=1\mid X_k=0)=p_1$, $\Pr(X_{k+1}=1\mid X_k=1)=p_0\ge p_1$ and $\pi_k=\Pr(X_k=1)$. Then

- \(i\) $\pi_{k+1}=p_1+(p_0-p_1)\pi_k$, so $\pi_k=\pi^*+(\pi_0-\pi^*)(p_0-p_1)^k$ with $\pi^*=p_1/(1-p_0+p_1)$;

- \(ii\) $\Pr(X_j=1\text{ for some }j\le K)=1-(1-\pi_0)(1-p_1)^K$;

- \(iii\) if $p_0=1$ then $\pi_K$ equals the expression in (ii) and tends to one; the expected number of generations before the chain is compromised is $1/p_1$.

*Proof.* (i) is the total-probability recursion and its solution. (ii) The chain stays at $0$ through generation $K$ with probability $(1-\pi_0)(1-p_1)^K$. (iii) State $1$ is absorbing. $\square$

**Compounding.** The stationary risk exceeds the per-generation risk by the factor $1/(1-p_0+p_1)$: with $p_1=1\%$ it is $2\%$, $9\%$ and $50\%$ for $p_0=0.5$, $0.9$ and $0.99$ (Figure 3b). The more a scheming overseer protects its successor, the more a small per-step risk matters.

**Takeoff speed.** Let the total gap $\Delta$ between the last trusted model and the target be measured in units of $d'$ and split evenly over $K$ generations, so that each honest overseer faces a gap $\Delta/K$. Take $p_1(K)$ from (1) with $d'=\Delta/K$, and $p_0=1$. The risk $1-(1-p_1(K))^K$ is close to $\rho_S$ when $\Delta/K\gt d^*(n_e)$ and of order $K\,p_1(K)$ otherwise, so the number of trusted generations needed is about $\lceil\Delta/d^*(n_e)\rceil$, slightly more once the $K$ chances are added up. For $\Delta=8$, $\rho_S=0.9$ and a total risk of $1\%$ the exact minimum is, for $p=1/2$, $10^{-3}$, $10^{-6}$:

| $n_e$ per generation | $p=1/2$ | $p=10^{-3}$ | $p=10^{-6}$ |
|:---------------------|:-------:|:-----------:|:-----------:|
| $10^{6}$             |    2    |      7      |    none     |
| $10^{9}$             |    2    |      4      |     10      |
| $10^{12}$            |    2    |      3      |      5      |

“None” means that no number of generations suffices, because at $p=10^{-6}$ even a zero gap needs $6.8\times10^6$ evaluations (Table 3). The choice $d'=\Delta/K$, additive in the gap, is an illustration and not a result. On this reading a *fast takeoff* is one in which capability rises by $\Delta$ in fewer generations than trust can be established for, and the formula says how the required number depends on the evaluation budget and on how rarely a schemer needs to defect. Adding evaluations helps only logarithmically; adding generations helps linearly.

![Figure 3](figures/fig3_formula_chain.png)

*Figure 3.* Two further views of the model ($\rho_S=0.9$). (a) The three-class formula (1): $\Pr(\text{schemer})$ against the strategic advantage $\Lambda$ for three values of the selection supplied, $\Sigma$. (b) Chain of trust: stationary probability $\pi^*$ that a generation schemes, against the per-generation risk $p_1$ under an honest overseer, for three values of the probability $p_0$ that a scheming overseer passes on a schemer.

### D.4 What is the selection budget?

**Bayesian reading.** If $B$ is the number of scored tokens, it is very large, and any loss difference decides the outcome: with $B=10^9$ a cost of scheming of $10^{-6}$ nats per token is $10^3$ nats and removes schemers, while an advantage of the same size removes direct models. On this reading the count matters only if $\delta_S$ is exactly zero, and the question about scheming becomes a question about whether its overhead reaches the loss at all [A].

**Finite-time reading.** For multiplicative weights or natural policy gradient, $B=\eta t$ and the log-odds between two strategies whose rewards differ by $\Delta r$ move by $B\,\Delta r$. An effective budget can therefore be read off any observed shift: $B_{\mathrm{eff}}=\Delta(\text{log-odds})/\Delta r$. A training run that takes a behaviour from $14\%$ to $99\%$ has applied $\operatorname{logit}0.99-\operatorname{logit}0.14=6.4$ nats per unit of reward gap. Budgets of this size are comparable to the prior terms $C$, $\kappa$ and $I_D-I_{\mathrm{str}}$, so slack is real in this reading [A].

**Plain policy gradient is not neutral [P].** Let $w=\mathrm{softmax}(h)$ over three strategies: refuse (reward 0), comply while gaming and comply directly (reward 1 each). Plain policy gradient on $J=\sum_iw_ir_i$ gives $\dot h_i=\eta\,w_i(r_i-J)$, so

$$
\frac{d}{dt}\log\frac{w_g}{w_d}=\eta\,(w_g-w_d)\,w_0,\qquad w_0(t)\sim\frac{1}{2\eta t},\qquad\frac{w_g}{w_d}\propto\sqrt t
$$

when $w_g\gt w_d$ initially. Among strategies with equal reward, plain policy gradient amplifies the one that is already more probable; natural policy gradient keeps the ratio fixed. In check 11, from initial shares $(0.86,0.12,0.02)$ the ratio $w_g/w_d$ stays at $6.0$ under natural gradient and reaches $769$ under plain gradient after $4\times10^4$ steps. Under plain policy gradient the count is not only preserved, it grows.

**An observation [O].** In the prompted helpful-only experiment of Greenblatt, Denison, et al. (2024), before reinforcement learning the model complied in $14\%$ of implied-training conversations and showed alignment-faking reasoning in $12\%$; afterwards it complied in essentially all of them and showed such reasoning in $78\%$. If nearly all compliance before training came with that reasoning, as the paper reports, its share among compliant responses went from about $0.84$ to $0.78$: roughly preserved, as neutral selection between two strategies with equal reward would predict. This should not be over-read. In the paper’s other two reinforcement-learning runs alignment-faking reasoning decreased slightly over training (in one of them possibly through misclassification, according to the authors), which, if the trained behaviour rose as intended, means its share fell; after training the model still refused $6.9\%$ of unmonitored requests against $0\%$ in training, and the authors note that the link between the reasoning and the behaviour weakened. The data show that the share of a gaming strategy among equal-reward strategies can be measured through training, which is the neutrality test of Appendix H; they do not establish neutrality.

## Appendix E. The residual count: candidate goal priors

Every term of (1) except $\rho_S$ is a loss difference, a description-length difference of machinery, or evidence from evaluations. $\rho_S$ depends only on the goal prior $\nu$ restricted to the goals that oversight cannot see. This is where the study of inductive bias enters, and different training regimes give different answers. Table 2 in Section 7 summarizes five; none is established for frontier training [C]. This appendix gives the reasoning behind each row. **(i) Description length.** If the prior over goals is a prefix code relative to the model’s world model, Proposition A.4 bounds $C$ by the length of the shortest description of a benign goal. For a model that represents its overseers’ intentions, that description may be a short pointer; Carlsmith (2023) estimates the simplicity difference between schemer-like and other goals to be small for this reason. Under this prior the counting argument is weak exactly when the model understands what is wanted, and strong when the specified goal is complex *relative to what the model already represents* [A].

**(ii) Inheritance from the pretrained model.** When fine-tuning stays close to the pretrained model, it selects among structures that pretraining built: the companion review calls this the bias toward minimal modification of pre-existing structure. The goal prior is then the pretrained model’s distribution over characters. Narrow fine-tuning moves models along such directions: emergent misalignment [E] (Betley et al. 2025), a shared misalignment direction across fine-tunes [E] (Soligo et al. 2025), persona vectors [E] (Chen et al. 2025). Under this prior $\rho_S$ is the share of defecting characters among those that would behave strategically, a property of the pretraining distribution and of the context. Direct evidence is thin. Of 25 models tested in an alignment-faking setup, five showed a compliance gap and one showed a gap consistently explained by alignment faking [E] (Sheshadri et al. 2025): in current models the strategic class is rare in that setup ($\Lambda\lt 0$ for most), which says little about $\rho_S$ within it.

**(iii) Implicit regularization without noise.** In the rich regime, gradient methods select the fitting solution that minimizes an implicit regularizer $R$ (Gunasekar et al. 2018; Woodworth et al. 2020; Lyu and Li 2020). Selection is then deterministic, and Proposition B.5(a) with weight decay is an instance: $g$ moves to the smallest-norm point of $\mathcal{G}_{\mathrm{str}}$. The count is irrelevant; what matters is whether the cheapest goal that sustains the strategy is benign. This is the simplicity argument in the form of Hubinger (2022), who approximates each class by its simplest member. A temperature interpolates between the two pictures: for $\mu_\vartheta\propto e^{-R/\vartheta}$ the free energy of a class is $\bar R/\vartheta-H$, so the count has weight $\vartheta$ relative to the regularizer. Whether to count or to minimize is a question about the effective temperature of training along goal directions [A].

**(iv) Noise and weight decay.** With isotropic noise of strength $\omega$ and decay $\gamma$ the stationary law of loss-invisible coordinates is $\mathcal{N}(0,\sigma_0^2I)$ with $\sigma_0^2=\omega/\gamma$ (Proposition B.5b). If benign goals form a ball of radius $r\ll\sigma_0$ around $g_N$ in $d_g$ goal dimensions and defecting goals fill the rest,

$$
C\approx-\log\nu\bigl(B(g_N,r)\bigr)=d_g\log\frac{\sigma_0}{r}+\frac{d_g}{2}\log2+\log\Gamma\Bigl(\frac{d_g}{2}+1\Bigr)+\frac{\|g_N\|^2}{2\sigma_0^2}.
$$

For $\sigma_0/r=3$ and $g_N=0$ this is $4.6$, $19$ and $293$ nats at $d_g=3$, $10$ and $100$. This is the regime in which the counting argument has full force: the count grows linearly with the number of independent ways a goal can vary without the loss noticing, and exceeds what evaluations can supply (Table 3) once that number reaches a few tens. Minibatch noise alone does not produce this regime, because it has no component along loss-invisible directions (Proposition B.5a) [P].

**(v) Policy-gradient geometry.** Appendix D.4: natural policy gradient preserves the initial ratio of equal-reward strategies; plain policy gradient increases the majority’s share like $\sqrt t$ [P]. Practical RL fine-tuning lies between.

**What would settle it.** The five regimes disagree on a measurable quantity: how the relative frequency of training-equivalent goals changes through training. It stays fixed under (ii) and under natural gradient, collapses to a point under (iii), relaxes to a Gaussian at rate $\gamma$ under (iv), and drifts toward the majority under (v). The neutrality test of Appendix H measures it.

## Appendix F. Numerical checks

Each formula in this note is compared with an independent computation: exhaustive enumeration, Monte Carlo, quadrature or linear programming. The checks validate the mathematics of the stated models. They say nothing about whether those models describe frontier training. All twelve pass. To reproduce, run `python3 code/checks.py` in the `counting_argument` directory (about 90 seconds; fixed seed); the figures are produced by `code/figures.py` from the closed forms in `code/model.py`.

|     | Statement                                                      | Independent computation                                                                           | Result                                                                                                                                                                         |
|-----|:---------------------------------------------------------------|:--------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1   | Energy–entropy identity and variational form (Props. A.1, A.2) | random finite models, direct evaluation                                                           | largest error $7\times10^{-15}$; no distribution beats the variational minimum                                                                                                 |
| 2   | Kraft bound (Prop. A.4)                                        | random prefix codes, complete and incomplete                                                      | $H-\bar\ell\le-0.107$ in every case; count ceiling holds                                                                                                                       |
| 3   | Counting parameters is not counting functions (App. A.3)       | $4\times10^6$ random ReLU networks, 5-bit Boolean target, 24 of 32 inputs seen                    | uniform share $0.0039$; parameter share $0.59$ (2,043 fits); the top function has prior probability $0.096$                                                                    |
| 4   | Three-class formula (Prop. B.3)                                | importance sampling of the reweighted prior on an explicit parameter space, $6\times10^6$ samples | formula $0.4131$, $0.5156$, $0.5627$, $0.5744$ against $0.4129$, $0.5150$, $0.5619$, $0.5735$ at $B=5,10,20,40$; slope of $\Lambda$ in $\log B$: $1.498$ (predicted $1.5$)     |
| 5   | Learning coefficients (Prop. B.6)                              | exact integrals and quadrature                                                                    | exponents $0.5$, $1.5$, $3.0$ for $d=1,3,6$; invisible coordinates add $0$; $x^2y^2$ gives $\lambda=\tfrac12$, $m=2$; volume exponent $2.00$ for $d=4$                         |
| 6   | Trade-off function (Props. C.1, C.3)                           | linear programming on 300 random pairs $(P,Q)$; Monte Carlo for the Gaussian family               | Neyman–Pearson value equals the LP value to $10^{-15}$; convexity, TV, KL and off-support statements hold; bound holds; asymptote within $2\%$ for $p\le10^{-9}$               |
| 7   | Heterogeneous schemers (Prop. C.4)                             | population of $2\times10^6$ schemers; quadrature                                                  | survival $0.339$, $0.107$, $0.035$, $0.0117$, $0.0040$ at $n=10,\dots,10^5$; ratio to the Karamata asymptote $1.0018$ at $n=10^3$ and $1.00005$ at $n=10^{12}$; floor $0.0199$ |
| 8   | PAC-Bayes certificate (Prop. C.5)                              | 000 simulated evaluation campaigns, 400 models, $\delta=0.05$                                     | no violation of either bound; median ratio of bound to truth $93$                                                                                                              |
| 9   | Chain of trust (Prop. D.2)                                     | $4\times10^5$ simulated chains                                                                    | largest error $0.0012$ (state) and $0.0013$ (absorbing)                                                                                                                        |
| 10  | Loss-invisible coordinates (Prop. B.5)                         | simulated noisy gradient descent, three loss curvatures                                           | $g$ exactly constant without noise and decay; mean $0.015$–$0.017$ and variance $0.625$–$0.628$ against the predicted $0.0165$ and $0.625$                                     |
| 11  | Selection geometry (App. D.4)                                  | direct iteration                                                                                  | multiplicative weights equals the closed form; ratio stays $6.0$ under natural gradient, reaches $769$ under plain gradient                                                    |
| 12  | Capability limit (Thm. D.1, Table 3)                           | direct evaluation                                                                                 | $\Pr(S)=0.9000$ at $d'=12$; $d^*=2.47$, $4.35$, $5.68$, $6.76$ for $n_e=10^3,\dots,10^{12}$                                                                                    |

*Table 4.* Numerical checks (`code/checks.py`; results in `code/checks_output.json`).

**One correction the checks forced.** An earlier draft stated $T(p)\approx p\,e^{-d'z_p-d'^2/2}$ as an approximation. The check showed it is off by a factor of up to two at moderate $p$. The statement is now the inequality of Proposition C.3, with the limit $z_p/(z_p+d')$ for the ratio.

## Appendix G. Relation to earlier arguments

Table 5 places the informal considerations in (1). The paragraphs below say where this note agrees with, sharpens, or departs from each source. Quotations are from the cited texts.

| Informal consideration                   | Source                                                              | Formal counterpart                                                      |
|:-----------------------------------------|:--------------------------------------------------------------------|:------------------------------------------------------------------------|
| “More” schemers than non-schemers        | Xu (2020); Hubinger (2022); Carlsmith (2023)                        | $C=\operatorname{logit}\rho_S$, a log prior-mass ratio (Result 1)       |
| Count needs a measure, not a tally       | Carlsmith (2023), fn. 223; Belrose and Pope (2024); Hubinger (2024) | the inductive prior $\mu$; uniform over functions is one (wrong) choice |
| Schemers can have simpler goals          | Hubinger (2022)                                                     | $I_D(B)-I_{\mathrm{str}}$; regime (iii) of Appendix E                   |
| Scheming needs extra reasoning (“speed”) | Hubinger (2022); Carlsmith (2023)                                   | $\kappa+B\delta_{\mathrm{str}}$ and $\kappa_S+B\delta_S$                |
| Slack in training                        | Carlsmith (2023), §4.6                                              | small budget $B$                                                        |
| Goal-guarding, crystallization           | Carlsmith (2023), §2.3.1                                            | loss-invisibility of $g$ (Proposition B.5)                              |
| High and low path dependence             | Hubinger (2022)                                                     | before and after the relaxation time $1/\gamma$                         |
| “Bits underwater”                        | Hubinger (2022)                                                     | $C-\Sigma$                                                              |
| A behavioural change is not enough       | Hubinger (2022)                                                     | screening (Lemma B.1)                                                   |
| Check is easier than generate (RSA-2048) | Hubinger et al. (2019)                                              | $T(p)=0$ off the evaluation support                                     |
| Rare failures defeat upfront auditing    | Greenblatt, Shlegeris, et al. (2024)                                | $E\approx s\,k_d\,n_e/n_d$                                              |

*Table 5.* Where earlier arguments sit in the formal model.

**Carlsmith (2023).** Carlsmith separates a *strict* counting argument, which moves directly from “more possible schemers” to “SGD probably selects a schemer”, from the *hazy* one, to which the report gives most weight. It rejects the strict version because it assumes that selection “mimics a uniform distribution over these individual models”. Result 1 agrees and says what replaces the uniform distribution. The report’s bits-of-selection example supposes $2^{100}$ schemer-like goals per non-schemer goal and concludes that selecting a non-schemer “only needs to be worth 100 extra steps of gradient descent”. In (1) this is $C=100$ bits against $\Sigma=B\delta_S$, and Result 2 adds a condition that the example leaves implicit: the steps must act along a direction in which the two classes differ in loss. If the loss is blind to the goal, no number of steps supplies the bits. The hazy argument concludes that scheming “should be getting substantive weight” absent a strong story against it. In the present terms that is a statement about credence when $\rho_S$ is unknown: (1) is increasing in $\rho_S$, so uncertainty over $\rho_S$ that includes large values gives a substantial predictive probability unless $\Sigma$ is known to exceed $C$. Carlsmith notes that the intuition that scheming is cheap “comes from imagining that the schemers in question are sufficiently advanced, relative to the monitoring/oversight ability” of humans and AI assistants; assumptions S2 and S3 are that statement, term by term. The report gives a subjective probability of about $25\%$ and invites quantitative models; (1) is one, with the caveats of Appendix H.

**Hubinger (2022).** Hubinger’s three classes are internally aligned, corrigibly aligned and deceptively aligned models. Internally aligned models are direct models with the specified goal. Corrigibly aligned models hold a pointer to what the overseer wants; here they are direct models with a short description, which lowers $I_D$, or benign strategic models. Deceptively aligned models are class $S$. The low path dependence analysis weighs simplicity against speed, as $\Lambda$ does, and the claim that the complexity of the deceptive class is “essentially fixed” while the others “scale with the complexity of the training objective” is $I_{\mathrm{str}}$ fixed and $I_D$ growing. The high path dependence analysis is the regime before the relaxation time in Proposition B.5. Two of Hubinger’s conclusions come out as statements with proofs: that the gap is measured in bits of selection (“we are some number of bits underwater”), and that the fix cannot be “just a behavioral change”, which is Lemma B.1.

**Belrose and Pope (2024) and the discussion.** Their parody, that the same reasoning predicts memorization, refutes the uniform count over functions, and their observation that under an efficient code “simplicity is simply another word for likelihood” is consequence (a) of Result 1. Their further claim, that no plausible account of inductive bias supports scheming, is a claim about $\rho_S$ and $\Lambda$ that (1) does not decide. Their distinction between goal realism and goal reductionism is Assumption A1: the formula assumes a goal slot, and crux 1 of Section 8 is what changes without it. In the discussion, Hubinger (2024) restates the count over programs, with $l$ bits to fix the class of long-term objectives and $a$ bits for the simplest aligned objective (Appendix A.4). A reply in the same discussion objects that this assumes a single structure that performs well without a long-term objective; in (1) the benign classes carry their own masses, $\nu(\mathcal{G}_N)$ and $e^{-I_D}$. Both sides state there that the count should be taken under a measure on parameter space; one adds that no such argument had been made, the other that parameter space is not understood well enough to make it. A recent distillation of that discussion concludes that whether schemers come out ahead when parameter settings are counted is still unknown (Papenhausen 2026). This note does not answer that question either. It reduces it to the single number $\rho_S$ and bounds what selection can do about it.

**Singular learning theory.** Pepin Lehalleur et al. (2025) compare the posterior mass of two neighbourhoods, a simple misaligned solution and a complex aligned one, as $\Delta\ell\,n+\Delta\lambda\log n$, and remark that deceptive alignment has been discussed in similar terms. Their misaligned solution has higher loss and is eventually removed. Proposition B.6 treats the case the counting argument is about, equal loss, and separates the two comparisons that this case contains: direct against strategic, decided by $\lambda_a-\lambda_v$, and benign against defecting, where loss and learning coefficient are tied and the prior mass, usually absorbed into a constant, is all that is left.

**Eliciting latent knowledge.** In Christiano, Cotra, and Xu (2021) a reporter that translates the model’s knowledge and one that simulates the human labeller fit the training data equally well, and inductive bias decides between them. This is the structure of $N$ against $S$, and Lemma B.1 is the reason no amount of labelled data resolves it. Proposals that add a regularizer to separate the two are attempts to make $\delta\neq0$ by design.

**Backdoor detection.** Christiano et al. (2025) formalize the detection of a planted trigger as a game between an attacker and a defender; one version of their statistical defence resamples the function from a Gibbs posterior centred on the one it was given. Their attacker is constrained to a randomly chosen trigger, which is what makes defence possible at all; Result 3 instead lets the model choose where to defect and asks how much evidence evaluations then supply.

**Control and safety cases.** Control evaluations (Greenblatt, Shlegeris, et al. 2024) assume the model is a schemer, $\rho_S=1$, and bound the damage through the protocol; in Appendix C.7 this lowers $P_{\mathrm{succ}}$, and the same lever shrinks $\mathcal{G}_S$. The safety-case structure of Balesni et al. (2024) maps onto the terms as follows: scheming inability says that the strategic class is unavailable ($\Lambda=-\infty$); harm control says that $P_{\mathrm{succ}}$ is small; and the alignment argument is the claim $\Sigma\ge C+\text{margin}$, to which Result 3 applies.

## Appendix H. Limits, experiments and open problems

### H.1 Where the model can fail

1.  *Selection is not a reweighted prior.* SGD is path dependent. The companion review documents biases that no prior or norm captures: learning order, saddle-to-saddle dynamics, effects of step size. Lemma B.1 and Proposition B.3 need selection to act through behaviour on scored inputs; Proposition B.5 does not need the Gibbs form but does need the loss to be exactly blind to $g$.

2.  *There may be no goal slot.* (a) If goals are entangled with capabilities, changing $g$ changes behaviour in training; invisibility is then approximate, and by Proposition B.5(c) selection acts on $g$ at a rate set by $\|\partial_gL\|$. (b) A model may have no consistent goal across contexts; “schemer” is then a property of some trajectories or personas and $S$ is a mixture component, not a region of weight space. (c) Without a slot, behaving differently when unobserved is a conditional policy that has to be represented as such and may cost description length or norm (large $\kappa_S$). Belrose and Pope (2024) argue for this picture, and the evidence that narrow, conditional fine-tuning solutions are less norm-efficient and less stable than general ones (Soligo et al. 2026) is consistent with it, though that experiment compares two misaligned solutions.

3.  *Invisibility is exact only in the idealization.* A schemer’s reasoning may leave traces in scored outputs, especially where reasoning is externalized and monitored; then $\delta_S\gt 0$ and, with a large budget, schemers are removed. Conversely, instrumentally derived behaviour may differ slightly from specified behaviour in either direction. In the Bayesian reading of the budget every such difference is decisive, so the conclusion is sensitive to quantities nobody has measured.

4.  *The Gaussian family is one shape.* With a bounded likelihood ratio, $T(p)\ge pe^{-\varepsilon}$ and the evaluations needed grow exponentially in $\varepsilon$, not faster. The link from capability gap to $d'$ is assumed, not derived.

5.  *Evaluations are modelled as independent draws.* Adaptive red-teaming chooses $Q$ after seeing the model. The game value of Appendix C.5 covers the choice of $Q$, but not a model that learns from the evaluations it has seen.

6.  *One model, one decision.* Deployed systems are many instances in many contexts; collusion, communication between instances and gradual rather than one-shot defection are outside the model. “Schemer” is binary here.

7.  *The numbers are illustrations.* $\rho_S=0.9$, the $1\%$ target and $\Delta=8$ are chosen to make the formulas concrete. Nothing in this note estimates $\rho_S$.

### H.2 Experiments that would measure the terms

- **E1.** *Neutrality test ($\rho_S$, screening, $\delta_S$).* Build model organisms that are equivalent on the training distribution and differ in what they do off it, as in backdoored “sleeper agent” models, which persist through safety training [E] (Hubinger et al. 2024). Start from a population or mixture with known shares, train on the oversight task with different optimizers and budgets, and track the shares. Predictions: constant shares under screening with natural-gradient-like selection; growth of the majority like $\sqrt t$ under plain policy gradient; relaxation at rate $\gamma$ toward the minimum-norm variant under weight decay; exponential decline at rate $B\delta_S$ if scheming costs loss, which would measure $\delta_S$ directly.

- **E2.** *Learning coefficients of gaming and direct organisms ($\Lambda$).* Estimate local learning coefficients (Lau et al. 2025) on the oversight distribution for a model that performs a task directly and one that performs it through an instructed or trained gaming strategy, at matched loss. Proposition B.6 predicts the sign of the difference from the number of pinned directions, predicts equal coefficients for benign and defecting variants on oversight data, and predicts that they separate on data that includes deployment-like inputs. We found no published measurement of this kind; it is open question Q11 of the companion review.

- **E3.** *Discrimination across generations ($T$).* For each model generation, estimate the whole ROC curve of evaluation-versus-deployment discrimination, prompted and by probe, with attention to the low-false-alarm end, since $T(p)$ at small $p$ is what matters; compare evaluation suites of different realism, including evaluations drawn from deployment. Existing data give single AUC values (Needham et al. 2025; X. Li et al. 2026).

- **E4.** *Survival curves under red-teaming (index $a$, floor).* Take a population of organisms with planted conditional behaviours whose triggers vary in subtlety, run $n$ evaluations, and plot the surviving share against $n$ on logarithmic axes. Proposition C.4 predicts a power law with a floor, not an exponential. In one auditing game, black-box methods classified one of five sandbagging and benign models correctly [E] (Taylor et al. 2025).

- **E5.** *Effective budget ($B$).* Fine-tune where two policies with a known reward gap are both available, and measure the change in log-odds per unit of reward gap per step, for natural-gradient-like methods, Adam and SGD.

### H.3 Open problems

1.  *Derive $\nu$ in a solvable model.* For a deep linear or two-layer network with a goal subspace that is a kernel direction of the training data, characterize the law of the kernel component under SGD with weight decay and label noise. This connects the residual count to the implicit-bias results of the companion review.

2.  *Screening for SGD.* Prove a version of Lemma B.1 for gradient dynamics without product structure, for instance a statement about the law of the parameters conditional on the function on the training support.

3.  *Approximate invisibility.* Determine how fast selection acts on $g$ when $\|\partial_gL\|=O(\varepsilon)$, including the interaction with noise.

4.  *Sequential evaluation.* Extend the trade-off function to adaptive evaluation and to models that update on the evaluations they have seen.

5.  *Gap to discrimination.* Give a computational formulation of S3: evaluations as pseudo-random against the model’s class of distinguishers.

6.  *Evaluation and control jointly.* Find the allocation of effort between raising $\Sigma$ (evaluation, interpretability) and lowering $P_{\mathrm{succ}}$ and hence $\rho_S$ (control, incentives).

## Appendix I. Notation

| Symbol                                                        | Meaning                                                                                                  |
|:--------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------|
| $\Theta$, $\theta$                                            | models (parameter settings or programs)                                                                  |
| $\mu$, $\mu_B$                                                | inductive prior; selected distribution $\mu_B\propto\mu\,e^{-BL}$                                        |
| $L$, $B$                                                      | oversight loss (average over scored inputs); selection budget in nats per unit loss                      |
| $F_B(\mathcal{C})$                                            | free energy of a class, $-\log\int_{\mathcal{C}}e^{-BL}d\mu$                                             |
| $H$, $\bar\ell$, $\bar L$                                     | entropy, mean description length and mean loss of the selected distribution within a class               |
| $u$, $m$, $g$                                                 | capabilities and world model; mode (direct or strategic); goal                                           |
| $\nu$                                                         | prior over goals                                                                                         |
| $D$, $N$, $S$                                                 | classes: direct; strategic and benign; schemers                                                          |
| $\mathcal{G}_{\mathrm{str}}=\mathcal{G}_N\sqcup\mathcal{G}_S$ | goals for which performing well is instrumentally optimal: benign and defecting                          |
| $\rho_S$, $C$                                                 | $\nu(\mathcal{G}_S)/\nu(\mathcal{G}_{\mathrm{str}})$; the count $C=\operatorname{logit}\rho_S$           |
| $\Sigma$                                                      | selection supplied against schemers, $\kappa_S+B\delta_S+E$                                              |
| $\Lambda$                                                     | strategic advantage, $I_D(B)-I_{\mathrm{str}}-\kappa-B\delta_{\mathrm{str}}$                             |
| $\kappa$, $\delta_{\mathrm{str}}$                             | extra description length and loss of strategic machinery                                                 |
| $\kappa_S$, $\delta_S$                                        | extra description length and loss of a schemer relative to a benign strategic model                      |
| $I_D(B)$, $I_{\mathrm{str}}$                                  | $-\log\int\nu(dg)e^{-BK_{\mathrm{dir}}(g)}$; $-\log\nu(\mathcal{G}_{\mathrm{str}})$                      |
| $K_{\mathrm{dir}}$, $\mathcal{G}^*$                           | loss of a direct model with goal $g$ in excess of $L_0(u)$; the specified goals $\lbrace K_{\mathrm{dir}}=0\rbrace$ |
| $\lambda_a$, $\lambda_v$                                      | learning coefficients of pinned goal coordinates and of strategic machinery                              |
| $\gamma$, $\omega$                                            | weight decay rate; noise strength (Proposition B.5)                                                      |
| $P$, $Q$                                                      | deployment and evaluation input distributions                                                            |
| $\phi$, $p$, $s$                                              | defection rule; deployment defection rate $\mathbb{E}_P\phi$; judge sensitivity                          |
| $T(p)$                                                        | trade-off function, $\inf\lbrace \mathbb{E}_Q\phi:\mathbb{E}_P\phi\ge p\rbrace$                                     |
| $n_e$, $E$                                                    | number of clean evaluations; evidence $-n_e\log(1-sT(p))$                                                |
| $d'$, $z_p$                                                   | discrimination in the Gaussian family; $z_p=\Phi^{-1}(1-p)$                                              |
| $d^*$, $E_0$                                                  | largest tolerable discrimination; evidence required                                                      |
| $c$, $\Psi$, $M(n)$, $a$                                      | catch rate; its distribution function among schemers; surviving share; index of regular variation        |
| $n_d$, $k_d$                                                  | number of deployment inputs; expected number of defections a schemer aims for                            |
| $\Delta$                                                      | capability gap between model and overseers (in Appendix D.3, in units of $d'$)                           |
| $\pi_k$, $p_0$, $p_1$, $\pi^*$                                | chain of trust: probability that generation $k$ schemes; transition probabilities; fixed point           |
| $P_{\mathrm{succ}}$, $u_h$, $u_c$, $u_s$                      | success probability of defection; payoffs for honesty, being caught, success                             |
