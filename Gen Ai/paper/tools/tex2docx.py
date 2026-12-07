"""Convert main.tex (IEEEtran) into an IEEE-style Word document via pandoc.

usage: python tools/tex2docx.py main.tex out.docx
"""
import re
import subprocess
import sys
import zipfile
import shutil
import tempfile
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
root = src.parent
tex = src.read_text(encoding="utf-8")

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

# ---------------------------------------------------------------- metadata
title = re.search(r"\\title\{(.*?)\}\s*\n\s*\\author", tex, re.S).group(1)
title = re.sub(r"\\\\\s*", " ", title).strip()
authors = []
for blk in re.findall(r"\\IEEEauthorblockN\{(.*?)\}\s*\\IEEEauthorblockA\{(.*?)\}\s*(?:\\and|\})", tex, re.S):
    name = blk[0].strip()
    lines = [re.sub(r"\\textit\{(.*?)\}", r"\1", l).strip() for l in re.split(r"\\\\", blk[1])]
    authors.append((name, [l for l in lines if l]))

abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
keywords = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S).group(1).strip()
body = tex.split("\\maketitle", 1)[1]
body = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body, flags=re.S)
body = re.sub(r"\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}", "", body, flags=re.S)
body = body.replace("\\end{document}", "")

# ---------------------------------------------------------------- bibliography
bib = re.search(r"\\begin\{thebibliography\}\{.*?\}(.*?)\\end\{thebibliography\}", body, re.S).group(1)
items = re.findall(r"\\bibitem\{(.*?)\}\s*(.*?)(?=\\bibitem|\Z)", bib, re.S)
num = {k: i for i, (k, _) in enumerate(items, 1)}
refs = "\n\n".join(f"[{num[k]}] {v.strip()}" for k, v in items)
body = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}",
              "\\\\section*{References}\n\n" + refs.replace("\\", "\\\\"), body, flags=re.S)


def cite(m):
    keys = [k.strip() for k in m.group(1).split(",")]
    return ", ".join(f"[{num[k]}]" for k in keys)


def fix(text: str) -> str:
    text = re.sub(r"~?\\cite\{(.*?)\}", lambda m: "\u00a0" + cite(m), text)
    refs_map = {"fig:arch": "1", "fig:retrieval": "2", "tab:retrieval": "I", "tab:main": "II", "alg:agent": "1"}
    text = re.sub(r"\\ref\{(.*?)\}", lambda m: refs_map.get(m.group(1), "?"), text)

    # small caps labels: upright capitals (math -> \mathrm)
    def math_sc(m):
        return re.sub(r"\\textsc\{(.*?)\}", lambda k: r"\mathrm{" + k.group(1).upper().replace(" ", r"\ ") + "}",
                      m.group(0))
    text = re.sub(r"\$[^$]*\$", math_sc, text)
    text = re.sub(r"\\textsc\{(.*?)\}", lambda m: m.group(1).upper(), text)
    # pending markers -> «…» (coloured red afterwards)
    text = re.sub(r"\\pending\[(.*?)\]", lambda m: "«" + re.sub(r"\\textbf\{(.*)\}", r"\1", m.group(1)) + "»", text,
                  flags=re.S)
    text = text.replace("\\pending", "«–»")
    return text


INLINE = {
    r"$C\subseteq\mathcal{D}$": r"\textit{C} ⊆ 𝒟",
    r"$Q$": r"\textit{Q}", r"$R$": r"\textit{R}", r"$c$": r"\textit{c}", r"$k$": r"\textit{k}",
    r"$m$": r"\textit{m}", r"$q$": r"\textit{q}",
    r"$R_k(q)$": r"\textit{R}\textsubscript{\textit{k}}(\textit{q})",
    r"$T=4$": r"\textit{T} = 4", r"$\geq$": "≥", r"$\mathcal{D}$": "𝒟", r"$_2$": r"\textsubscript{2}",
    r"$_{\textsc{Nei}}$": r"\textsubscript{NEI}", r"$_{\textsc{Ref}}$": r"\textsubscript{REF}",
    r"$_{\textsc{Sup}}$": r"\textsubscript{SUP}",
    r"$b=0.75$": r"\textit{b} = 0.75", r"$k=5$": r"\textit{k} = 5",
    r"$k_1=1.5$": r"\textit{k}\textsubscript{1} = 1.5", r"$m=10$": r"\textit{m} = 10", r"$n=3$": r"\textit{n} = 3",
    r"$q_0$": r"\textit{q}\textsubscript{0}",
    r"$q_1,\dots,q_n$": r"\textit{q}\textsubscript{1}, …, \textit{q}\textsubscript{\textit{n}}",
    r"$y\in\{\textsc{Sup},\textsc{Ref},\textsc{Nei}\}$": r"\textit{y} ∈ \{SUP, REF, NEI\}",
    r"$|\mathcal{D}|=5{,}240$": "|𝒟| = 5,240",
}
for k_, v_ in INLINE.items():
    body = body.replace(k_, v_)
body = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}",
              r"\\begin{figure}\\centering\\includegraphics[width=0.85\\columnwidth]{figures/equation1.png}\\end{figure}",
              body, flags=re.S)
left = sorted(set(re.findall(r"\$[^$]+\$", re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", "", body, flags=re.S))))
if left:
    print("WARNING: unconverted math:", left)
body = fix(body)
abstract = fix(abstract)
keywords = fix(keywords)

# section numbering IEEE style
sec_i = 0
sub_i = 0


def sec(m):
    global sec_i, sub_i
    sec_i += 1
    sub_i = 0
    return f"\\section*{{{ROMAN[sec_i - 1]}. {m.group(1)}}}"


def sub(m):
    global sub_i
    sub_i += 1
    return f"\\subsection*{{{chr(64 + sub_i)}. {m.group(1)}}}"


body = re.sub(r"\\(sub)?section\{(.*?)\}", lambda m: sub(type("M", (), {"group": lambda self, i: m.group(2)})()) if m.group(1) else sec(type("M", (), {"group": lambda self, i: m.group(2)})()), body)

# figures / algorithm / tables
body = body.replace("figures/architecture.pdf", "figures/architecture.png")
body = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}",
              r"\\begin{figure}\\centering\\includegraphics[width=\\columnwidth]{figures/algorithm.png}\\end{figure}",
              body, flags=re.S)
body = re.sub(r"\\caption\{(.*?)\}\n", lambda m: f"\\caption{{{m.group(1)}}}\n", body, flags=re.S)
fig_n = [0]
tab_n = [0]


def number_captions(m):
    env, inner = m.group(1), m.group(2)
    if "equation1.png" in inner or "algorithm.png" in inner:
        return m.group(0)
    if env == "figure":
        fig_n[0] += 1
        inner = inner.replace("\\caption{", f"\\caption{{Fig. {fig_n[0]}. ", 1)
    else:
        tab_n[0] += 1
        inner = inner.replace("\\caption{", f"\\caption{{TABLE {ROMAN[tab_n[0] - 1]}. ", 1)
    return f"\\begin{{{env}}}{inner}\\end{{{env}}}"


body = re.sub(r"\\begin\{(figure|table\*?)\}(.*?)\\end\{\1\}", number_captions, body, flags=re.S)

# Table I: flatten the two-level header for Word
body = re.sub(r"\\begin\{tabular\}\{lccccccc\}.*?\\midrule",
              r"\\begin{tabular}{lccccccc}\\toprule Retriever & R@1 & R@5 & R@10 & R@20 & Hit@5 & Hit@10 & ms/query\\\\ \\midrule",
              body, flags=re.S)
body = body.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
body = body.replace("\\setlength{\\tabcolsep}{4pt}", "")

head = r"""\documentclass{article}
\usepackage{amsmath,amssymb,graphicx,booktabs}
\begin{document}
"""
pre = "\n\n".join([
    f"\\noindent\\textbf{{\\textit{{Abstract}}---{abstract}}}",
    f"\\noindent\\textbf{{\\textit{{Index Terms}}---{keywords}}}",
])
work = Path(tempfile.mkdtemp())
(work / "doc.tex").write_text(head + "KWEND_MARKER_START\n\n" + pre + "\n\nKWEND_MARKER\n\n" + body + "\n\\end{document}\n",
                              encoding="utf-8")
shutil.copytree(root / "figures", work / "figures")

ref = work / "ref.docx"
subprocess.run(["pandoc", "-o", str(ref), "--print-default-data-file", "reference.docx"], check=True)
mid = work / "mid.docx"
subprocess.run(["pandoc", "doc.tex", "-o", str(mid), "--reference-doc", str(ref), "--resource-path", str(work)],
               cwd=work, check=True)

# ---------------------------------------------------------------- post-process XML
z = zipfile.ZipFile(mid)
files = {n: z.read(n) for n in z.namelist()}
doc = files["word/document.xml"].decode("utf-8")
styles = files["word/styles.xml"].decode("utf-8")

TNR = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'


def para(text, size=20, bold=False, italic=False, jc="center", after=0, caps=False):
    t = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    rpr = TNR + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + ("<w:caps/>" if caps else "") + \
        f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    return (f'<w:p><w:pPr><w:spacing w:before="0" w:after="{after}"/><w:jc w:val="{jc}"/></w:pPr>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{t}</w:t></w:r></w:p>')


# title + authors (single column)
front = para(title, size=48, after=240)
cells = ""
w = 9360 // max(1, len(authors))
for name, lines in authors:
    inner = para(name, size=22, after=40) + "".join(para(l, size=18, italic=(i == 0)) for i, l in enumerate(lines))
    cells += f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>{inner}</w:tc>'
grid = "".join(f'<w:gridCol w:w="{w}"/>' for _ in authors)
front += (f'<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>'
          + "".join(f'<w:{b} w:val="nil"/>' for b in ["top", "left", "bottom", "right", "insideH", "insideV"])
          + f'</w:tblBorders><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid><w:tr>{cells}</w:tr></w:tbl>')
front += para("", after=120)
sect_single = ('<w:p><w:pPr><w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
               '<w:pgMar w:top="1080" w:right="1022" w:bottom="1440" w:left="1022" w:header="720" w:footer="720" w:gutter="0"/>'
               '<w:cols w:space="720"/><w:type w:val="continuous"/></w:sectPr></w:pPr></w:p>')


def find_para_with(marker):
    i = doc.find(marker)
    s = doc.rfind("<w:p>", 0, i)
    s2 = doc.rfind("<w:p ", 0, i)
    s = max(s, s2)
    e = doc.find("</w:p>", i) + len("</w:p>")
    return s, e


s, e = find_para_with("KWEND_MARKER_START")
doc = doc[:s] + front + sect_single + doc[e:]
s, e = find_para_with("KWEND_MARKER<")
if s < 0 or "KWEND_MARKER<" not in doc:
    s, e = find_para_with("KWEND_MARKER")
doc = doc[:s] + doc[e:]

# body section: two columns, IEEE margins
doc = re.sub(r"<w:sectPr\s*/>\s*</w:body>|<w:sectPr\b(?![^>]*/>)(?:(?!<w:sectPr).)*?</w:sectPr>\s*</w:body>",
             '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="1022" w:bottom="1440" '
             'w:left="1022" w:header="720" w:footer="720" w:gutter="0"/><w:cols w:num="2" w:space="360"/>'
             '<w:type w:val="continuous"/></w:sectPr></w:body>', doc, flags=re.S)

# red pending markers
def red(m):
    return m.group(0)


doc = re.sub(r"<w:r>(<w:rPr>(?:(?!</w:rPr>).)*</w:rPr>)?<w:t([^>]*)>([^<]*«[^<]*)</w:t></w:r>",
             lambda m: m.group(0), doc)


def colour_runs(xml):
    out = []
    inside = False
    for part in re.split(r"(<w:r>.*?</w:r>|<w:r .*?</w:r>)", xml, flags=re.S):
        if part.startswith("<w:r") and "<w:t" in part:
            txt = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", part))
            start, end = "«" in txt, "»" in txt
            if start or end or inside:
                part = part.replace("«", "").replace("»", "")
                if "<w:rPr>" in part:
                    part = part.replace("<w:rPr>", '<w:rPr><w:color w:val="C00000"/>', 1)
                else:
                    part = re.sub(r"(<w:r[^>]*>)", r'\1<w:rPr><w:color w:val="C00000"/></w:rPr>', part, count=1)
            if start and not end:
                inside = True
            elif end:
                inside = False
        out.append(part)
    return "".join(out)


doc = colour_runs(doc)
# make the image width fit one column (about 3.4 in = 3109680 EMU)
def shrink(m):
    cx, cy = int(m.group(1)), int(m.group(2))
    maxw = 3100000
    if cx > maxw:
        cy = int(cy * maxw / cx)
        cx = maxw
    return f'cx="{cx}" cy="{cy}"'


doc = re.sub(r'cx="(\d+)" cy="(\d+)"', shrink, doc)

# ---------------------------------------------------------------- styles: Times New Roman 10 pt, IEEE headings
styles = re.sub(r"<w:rFonts [^>]*/>", TNR, styles)
styles = styles.replace("<w:docDefaults>", "<w:docDefaults>", 1)
m_ = re.search(r"<w:rPrDefault>.*?</w:rPrDefault>", styles, re.S)
if m_:
    styles = styles.replace(m_.group(0), "<w:rPrDefault><w:rPr>" + TNR + '<w:sz w:val="20"/><w:szCs w:val="20"/><w:lang w:val="en-US"/></w:rPr></w:rPrDefault>')


def set_style(sid, ppr_extra="", rpr_extra=""):
    global styles
    m = re.search(rf'<w:style [^>]*w:styleId="{sid}"[^>]*>.*?</w:style>', styles, re.S)
    if not m:
        return
    blk = m.group(0)
    blk = re.sub(r"<w:pPr>.*?</w:pPr>", "", blk, flags=re.S)
    blk = re.sub(r"<w:rPr>.*?</w:rPr>", "", blk, flags=re.S)
    blk = blk.replace("</w:style>", f"<w:pPr>{ppr_extra}</w:pPr><w:rPr>{TNR}{rpr_extra}</w:rPr></w:style>")
    styles = styles.replace(m.group(0), blk)


body_p = '<w:spacing w:before="0" w:after="60" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="202"/><w:jc w:val="both"/>'
set_style("BodyText", body_p, '<w:sz w:val="20"/><w:szCs w:val="20"/>')
set_style("FirstParagraph", body_p, '<w:sz w:val="20"/><w:szCs w:val="20"/>')
set_style("Compact", '<w:spacing w:before="0" w:after="40"/><w:jc w:val="both"/>', '<w:sz w:val="20"/><w:szCs w:val="20"/>')
set_style("Heading1", '<w:keepNext/><w:spacing w:before="160" w:after="80"/><w:jc w:val="center"/><w:outlineLvl w:val="0"/>',
          '<w:smallCaps/><w:color w:val="000000"/><w:sz w:val="20"/><w:szCs w:val="20"/>')
set_style("Heading2", '<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:outlineLvl w:val="1"/>',
          '<w:i/><w:color w:val="000000"/><w:sz w:val="20"/><w:szCs w:val="20"/>')
set_style("Caption", '<w:spacing w:before="60" w:after="120"/><w:jc w:val="center"/>', '<w:sz w:val="16"/><w:szCs w:val="16"/>')
set_style("ImageCaption", '<w:spacing w:before="60" w:after="120"/><w:jc w:val="center"/>', '<w:sz w:val="16"/><w:szCs w:val="16"/>')
set_style("TableCaption", '<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>', '<w:smallCaps/><w:sz w:val="16"/><w:szCs w:val="16"/>')

# smaller table text
doc = re.sub(r"(<w:tbl>.*?</w:tbl>)", lambda m: m.group(1) if "w:tblBorders><w:top w:val=\"nil\"" in m.group(1) else
             re.sub(r"<w:pPr>", '<w:pPr><w:spacing w:before="0" w:after="0"/>', m.group(1))
             .replace("<w:rPr>", '<w:rPr><w:sz w:val="15"/><w:szCs w:val="15"/>'), doc, flags=re.S)

def size_table(tbl, total, first_share):
    ncols = len(re.findall(r"<w:gridCol\b", tbl))
    if ncols == 0:
        return tbl
    first = int(total * first_share)
    rest = (total - first) // (ncols - 1) if ncols > 1 else 0
    widths = [first] + [rest] * (ncols - 1)
    tbl = re.sub(r"<w:tblGrid>.*?</w:tblGrid>",
                 "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>", tbl, flags=re.S)
    tbl = re.sub(r'<w:tblW [^>]*/>', f'<w:tblW w:w="{total}" w:type="dxa"/>', tbl, count=1)
    tbl = re.sub(r"<w:tblLayout [^>]*/>", "", tbl)
    tbl = tbl.replace("</w:tblPr>", '<w:tblLayout w:type="fixed"/><w:jc w:val="center"/></w:tblPr>', 1)

    def row(m):
        cells = re.findall(r"<w:tc>.*?</w:tc>", m.group(0), flags=re.S)
        r = m.group(0)
        for i, c in enumerate(cells):
            w = widths[min(i, len(widths) - 1)]
            c2 = re.sub(r"<w:tcW [^>]*/>", "", c)
            if "<w:tcPr>" in c2:
                c2 = c2.replace("<w:tcPr>", f'<w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>', 1)
            else:
                c2 = c2.replace("<w:tc>", f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>', 1)
            r = r.replace(c, c2, 1)
        return r

    tbl = re.sub(r"<w:tr\b.*?</w:tr>", row, tbl, flags=re.S)

    # uniform cell text: 7.5 pt, no indent, centred (first column left)
    def cell(m):
        c = m.group(0)
        first = c.startswith("<w:tc><w:tcPr><w:tcW w:w=\"%d\"" % widths[0])
        jc = "left" if first else "center"
        c = re.sub(r"<w:pPr>.*?</w:pPr>", "", c, flags=re.S)
        c = re.sub(r"<w:p>|<w:p ([^>]*)>", lambda k: k.group(0) + f'<w:pPr><w:spacing w:before="0" w:after="0"/><w:ind w:firstLine="0"/><w:jc w:val="{jc}"/></w:pPr>', c)
        c = re.sub(r"<w:r>(?!<w:rPr>)", '<w:r><w:rPr><w:sz w:val="15"/><w:szCs w:val="15"/></w:rPr>', c)
        c = re.sub(r"<w:rPr>(?![^<]*<w:sz)", '<w:rPr><w:sz w:val="15"/><w:szCs w:val="15"/>', c)
        return c

    return re.sub(r"<w:tc>.*?</w:tc>", cell, tbl, flags=re.S)


def sect(cols):
    c = '<w:cols w:num="2" w:space="360"/>' if cols == 2 else '<w:cols w:space="720"/>'
    return ('<w:p><w:pPr><w:spacing w:before="0" w:after="0"/><w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="1022" w:bottom="1440" w:left="1022" w:header="720" w:footer="720" '
            f'w:gutter="0"/>{c}<w:type w:val="continuous"/></w:sectPr></w:pPr></w:p>')


i_ = doc.find("Calls</w:t>")
if i_ > 0:
    t0 = doc.rfind("<w:tbl>", 0, i_)
    cap = doc.rfind("<w:p>", 0, t0)  # caption paragraph precedes the table
    cap = max(cap, doc.rfind("<w:p ", 0, t0))
    t1 = doc.find("</w:tbl>", i_) + len("</w:tbl>")
    tbl = size_table(doc[t0:t1], 10196, 0.2)
    doc = doc[:cap] + sect(2) + doc[cap:t0] + tbl + sect(1) + doc[t1:]

i_ = doc.find("ms/query</w:t>")
if i_ > 0:
    t0 = doc.rfind("<w:tbl>", 0, i_)
    t1 = doc.find("</w:tbl>", i_) + len("</w:tbl>")
    doc = doc[:t0] + size_table(doc[t0:t1], 4920, 0.16) + doc[t1:]

files["word/document.xml"] = doc.encode("utf-8")
files["word/styles.xml"] = styles.encode("utf-8")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
    for n, b in files.items():
        if not n.endswith("/"):
            zo.writestr(n, b)
print("wrote", out)
