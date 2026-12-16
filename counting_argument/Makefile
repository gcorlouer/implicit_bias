# Build the counting-argument report.
#   make pdf      - build counting_argument.pdf with latexmk (pdflatex + bibtex)
#   make md       - regenerate counting_argument.md (GitHub-flavored Markdown) via tools/tex2md.py
#   make figures  - redraw figures/*.pdf and figures/*.png from the closed forms in code/model.py
#   make checks   - run the twelve numerical checks (about 90 seconds); writes code/checks_output.json
#   make clean    - remove LaTeX auxiliary files, keeping sources, figures, .pdf and .md
# Requires latexmk, a TeX Live installation, pandoc, and python3 with numpy, scipy and matplotlib.

NAME    := counting_argument
LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error
TEX     := $(NAME).tex $(wildcard app_*.tex)
BIB     := references_extra.bib ../literature_review/references.bib
FIGS    := figures/fig1_evals.pdf figures/fig2_scaling.pdf figures/fig3_formula_chain.pdf

.PHONY: all pdf md figures checks clean

all: pdf md

pdf: $(NAME).pdf

$(NAME).pdf: $(TEX) $(BIB) $(FIGS)
	$(LATEXMK) $(NAME).tex

# tex2md needs the .aux file (section, theorem, table, figure and equation numbers), so md always runs
# latexmk first; latexmk does nothing if the PDF and .aux are up to date.
md: $(NAME).md

$(NAME).md: $(TEX) $(BIB) $(FIGS) tools/tex2md.py
	$(LATEXMK) $(NAME).tex
	python3 tools/tex2md.py --tex $(NAME).tex -o $(NAME).md

figures:
	python3 code/figures.py

checks:
	python3 code/checks.py

clean:
	latexmk -c $(NAME).tex
	rm -f $(NAME).bbl
