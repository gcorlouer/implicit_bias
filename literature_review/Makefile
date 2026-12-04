# Build the literature review.
#   make pdf    - build implicit_bias_review.pdf with latexmk (pdflatex + bibtex)
#   make md     - regenerate implicit_bias_review.md (GitHub-flavored Markdown) via tools/tex2md.py
#   make clean  - remove LaTeX auxiliary files, keeping .tex, .bib, .pdf and .md
# Requires latexmk, a TeX Live installation, pandoc and python3.

NAME    := implicit_bias_review
LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error

.PHONY: all pdf md clean

all: pdf md

pdf: $(NAME).pdf

$(NAME).pdf: $(NAME).tex references.bib
	$(LATEXMK) $(NAME).tex

# tex2md needs the .aux file (section, theorem and table numbers), so md always runs latexmk first;
# latexmk does nothing if the PDF and .aux are up to date.
md: $(NAME).md

$(NAME).md: $(NAME).tex references.bib tools/tex2md.py
	$(LATEXMK) $(NAME).tex
	python3 tools/tex2md.py --tex $(NAME).tex --bib references.bib -o $(NAME).md

clean:
	latexmk -c $(NAME).tex
	rm -f $(NAME).bbl
