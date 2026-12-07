# Build the research report "Implicit bias as selection along fibers".
#   make          - build implicit_bias_formalization.pdf with latexmk (pdflatex + bibtex)
#   make checks   - re-run the numerical checks (about six minutes; writes results/checks.json)
#   make figures  - redraw figures/checks.{pdf,png} from results/checks.json
#   make clean    - remove LaTeX auxiliary files, keeping .tex, .bib and .pdf
# Requires latexmk and a TeX Live installation; python3 with numpy (checks) and matplotlib (figures).
# The bibliography is shared with ../literature_review/references.bib; extra.bib holds the additions.

NAME    := implicit_bias_formalization
LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error

.PHONY: all pdf checks figures clean

all: pdf

pdf: $(NAME).pdf

$(NAME).pdf: $(NAME).tex extra.bib ../literature_review/references.bib figures/checks.pdf
	$(LATEXMK) $(NAME).tex

checks:
	python3 code/checks.py | tee results/checks_stdout.txt

figures:
	python3 code/make_figures.py

clean:
	latexmk -c $(NAME).tex
	rm -f $(NAME).bbl
