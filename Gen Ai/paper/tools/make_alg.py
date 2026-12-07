"""Render the algorithm of main.tex as a PNG (for the Word version)."""
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageChops

src = Path(sys.argv[1]).read_text(encoding="utf-8")
outdir = Path(sys.argv[2])
cap = re.search(r"\\begin\{algorithm\}.*?\\caption\{(.*?)\}", src, re.S).group(1)
body = re.search(r"(\\begin\{algorithmic\}.*?\\end\{algorithmic\})", src, re.S).group(1)
body = re.sub(r"\\textsc\{(\w+)\}", lambda m: r"\mathrm{" + m.group(1).upper() + "}", body)
doc = r"""\documentclass[10pt]{article}
\usepackage[paperwidth=3.6in,paperheight=6in,margin=0.05in]{geometry}
\usepackage{amsmath,amssymb,algorithm,algpseudocode,mathptmx}
\pagestyle{empty}
\begin{document}
\noindent\rule{\linewidth}{0.8pt}\\[-2pt]
\textbf{Algorithm 1} CAPTION\\[-6pt]
\rule{\linewidth}{0.4pt}
BODY
\vspace{-6pt}\noindent\rule{\linewidth}{0.4pt}
\end{document}
""".replace("CAPTION", cap).replace("BODY", body)
work = outdir / "_alg"
work.mkdir(parents=True, exist_ok=True)
(work / "alg.tex").write_text(doc, encoding="utf-8")
subprocess.run(["pdflatex", "-interaction=nonstopmode", "alg.tex"], cwd=work, capture_output=True)
subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", "alg.pdf", "alg"], cwd=work, check=True)
im = Image.open(work / "alg.png").convert("RGB")
bbox = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
im.crop((bbox[0] - 10, bbox[1] - 10, bbox[2] + 10, bbox[3] + 10)).save(outdir / "algorithm.png")
print("wrote", outdir / "algorithm.png")
