Evidence-Retrieving LLM Agents for Automated Fact-Checking of Scientific and Technical Claims
LaTeX source, IEEE conference format (IEEEtran)

Overleaf: New Project -> Upload Project -> select the ZIP, then Recompile.
Local:    pdflatex main.tex   (run three times)

Files
  main.tex                           paper source
  IEEEtran.cls                       IEEE class file v1.8b
  figures/architecture.pdf           system architecture (Fig. 1)
  figures/claims_scifact_local.pdf   predicted label per claim (Fig. 2)

Red text in the PDF marks what is still missing (\todo in main.tex).
Result tables between the AUTO markers are written by
`python make_report.py --tag local` in the project folder.
