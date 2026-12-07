Evidence-Retrieving LLM Agents for Automated Fact-Checking - LaTeX source (IEEE conference format)

Compile:  pdflatex main.tex   (run twice)
Overleaf: New Project -> Upload Project -> select this ZIP, then Recompile.

Files
  main.tex                      paper source (IEEEtran, conference mode)
  IEEEtran.cls                  IEEE class file v1.8b
  figures/architecture.pdf      system architecture (Fig. 1)
  figures/retrieval_recall.png  retrieval results (Fig. 2)

Values printed in red (\pending) are filled in from results/summary_main.md
after running `python evaluate.py` in the project repository.

Word version: python tools/tex2docx.py main.tex paper.docx (needs pandoc)
