# Build arxiv.pdf from arxiv.tex
#
# Usage:
#   make        # rebuild arxiv.pdf
#   make clean  # remove LaTeX auxiliary files (keeps arxiv.pdf)

MAIN := arxiv
PDF  := $(MAIN).pdf
TEX  := $(MAIN).tex
BIB  := $(MAIN).bib

LATEX  := pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX := bibtex

FIGURES := $(wildcard figures/*.png)

.PHONY: all clean

all: $(PDF)

$(PDF): $(TEX) $(BIB) $(FIGURES)
	$(LATEX) $(MAIN)
	$(BIBTEX) $(MAIN)
	$(LATEX) $(MAIN)
	$(LATEX) $(MAIN)

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out missfont.log
