#!/usr/bin/env python3
"""Convert counting_argument.tex to GitHub-flavored Markdown.

Adapted from literature_review/tools/tex2md.py. Additions: \\input files are
inlined, figures become PNG images, numbered equations get \\tag, \\eqref is
resolved, enumitem labels are written out, and several .bib files are accepted.

Usage (from counting_argument/, after a LaTeX build has produced the .aux file):

    python3 tools/tex2md.py [--tex counting_argument.tex] [--aux counting_argument.aux]
                            [--bib ../literature_review/references.bib --bib references_extra.bib]
                            [-o counting_argument.md]

Pipeline:
  1. Preprocess the LaTeX: inline \\input files; resolve \\ref and \\eqref from
     the .aux file; number sections, subsections, theorem-like environments,
     tables, figures and equations explicitly; turn the rigor macros into plain
     bracketed tags; replace the bibliography by a marker.
  2. pandoc: LaTeX -> pandoc Markdown (citations become [@key]).
  3. Insert the reference list (pandoc citeproc, default Chicago author-date
     style) between the main body and the appendix.
  4. pandoc: Markdown -> GFM with citeproc.
  5. Clean up for GitHub: $/$$ math, rewrite <, >, \\{, \\} and pipes inside math
     so that GitHub tables and math render, demote appendix headings, add the
     title, front matter and abstract.

Requires pandoc (tested with 3.1.3). Uses only the Python standard library.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

RIGOR = [("rP", "[P]"), ("rC", "[C]"), ("rE", "[E]"), ("rO", "[O]"), ("rA", "[A]"), ("pre", "[prelim.]")]
ENVS = ["theorem", "proposition", "conjecture", "definition", "remark", "lemma", "corollary", "assumption"]
ROMAN = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def braced(text, start):
    """Return (content, end) of the brace group opening at text[start] == '{'."""
    assert text[start] == "{"
    depth, k = 0, start
    while True:
        c = text[k]
        if c == "\\":
            k += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:k], k + 1
        k += 1


def load_labels(aux_text):
    labels = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux_text):
        labels[m.group(1)] = m.group(2)
    return labels


def rigor_tags(text):
    for mac, txt in RIGOR:
        text = re.sub(r"\\%s(?![A-Za-z])(\\ )?" % mac, lambda m, t=txt: t + (" " if m.group(1) else ""), text)
    return text


def inline_inputs(src, basedir):
    """Replace \\input{name} by the contents of name.tex (one level is enough here)."""
    def sub(m):
        name = m.group(1)
        if not name.endswith(".tex"):
            name += ".tex"
        return read(os.path.join(basedir, name))
    return re.sub(r"\\input\{([^}]*)\}", sub, src)


def written_labels(body):
    """Turn enumitem labels into explicit text, since Markdown lists cannot carry them.

    \\begin{enumerate}[label=(\\roman*)] ... \\item X  ->  \\begin{itemize} ... \\item (i) X
    \\item[\\textbf{S1}] X                              ->  \\item \\textbf{S1} X
    """
    opener = re.compile(r"\\begin\{enumerate\}\[((?:[^\[\]{}]|\{[^{}]*\})*)\]")
    while True:
        m = opener.search(body)
        if not m:
            break
        end = body.find("\\end{enumerate}", m.end())
        if end < 0:
            raise SystemExit("tex2md: unterminated enumerate")
        lm = re.search(r"label=((?:[^,{}]|\{[^{}]*\})*)", m.group(1))
        template = lm.group(1) if lm else "\\arabic*."
        count = [0]

        def item(_):
            count[0] += 1
            k = count[0]
            lab = (template.replace("\\roman*", ROMAN[k - 1]).replace("\\alph*", chr(96 + k))
                   .replace("\\arabic*", str(k)))
            return "\\item " + lab + " "
        block = re.sub(r"\\item(?![A-Za-z\[])\s*", item, body[m.end():end])
        body = body[:m.start()] + "\\begin{itemize}" + block + "\\end{itemize}" + body[end + len("\\end{enumerate}"):]
    return re.sub(r"\\item\[((?:[^\[\]{}]|\{[^{}]*\})*)\]", lambda m: "\\item " + m.group(1) + " ", body)


def preprocess(src, labels, figures):
    """Return (pandoc-ready LaTeX document, abstract LaTeX, title).

    `figures` is filled with (number, png path) for each figure, in order.
    """
    pre, body = src.split("\\begin{document}", 1)
    body = body.split("\\end{document}", 1)[0]

    title = ""
    m = re.search(r"\\title\{", pre)
    if m:
        title, _ = braced(pre, m.end() - 1)
        title = re.sub(r"\\vspace\*?\{[^}]*\}", "", title)
        title = re.sub(r"\\\\\s*", " ", title).strip()

    macros = "\n".join(l for l in pre.splitlines()
                       if l.startswith("\\newcommand") or l.startswith("\\DeclareMathOperator"))
    macros = macros.replace("\\DeclareMathOperator*{\\argmin}{arg\\,min}",
                            "\\newcommand{\\argmin}{\\operatorname*{arg\\,min}}")
    macros = macros.replace("\\DeclareMathOperator*{\\argmax}{arg\\,max}",
                            "\\newcommand{\\argmax}{\\operatorname*{arg\\,max}}")
    # rigor macros are replaced textually below
    macros = "\n".join(l for l in macros.splitlines()
                       if not re.match(r"\\newcommand\{\\(rP|rC|rE|rO|rA|pre)\}", l))

    am = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.S)
    abstract = am.group(1).strip() if am else ""
    body = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body, flags=re.S)
    body = re.sub(r"\\maketitle", "", body)
    for pat in [r"\\setcounter\{tocdepth\}\{\d+\}", r"\\tableofcontents", r"\\clearpage",
                r"\\phantomsection", r"\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}",
                r"\\bibliographystyle\{[^}]*\}", r"\\noindent", r"\\setlength\{[^}]*\}\{[^}]*\}"]:
        body = re.sub(pat, "", body)
    body = re.sub(r"\\appendix(?![A-Za-z])", "\n\nAPPXMARKER\n\n", body)
    body = re.sub(r"\\bibliography\{[^}]*\}", "\n\nREFSMARKER\n\n", body)
    body = re.sub(r"\\label\{endofmain\}", "", body)

    # \paragraph{X} -> bold run-in heading
    body = re.sub(r"\\paragraph\*?\{((?:[^{}]|\{[^{}]*\})*)\}", r"\\textbf{\1}", body)

    # \citet{a,b} -> \citet{a}; \citet{b} so that pandoc renders each as "Author (Year)"
    body = re.sub(r"\\citet\{([^}]*)\}",
                  lambda m: "; ".join("\\citet{%s}" % k.strip() for k in m.group(1).split(",")), body)

    # figures: a marker for the image (filled in after pandoc) followed by the caption as text
    def figure(m):
        inner = m.group(1)
        g = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", inner)
        j = inner.find("\\caption{")
        if not g or j < 0:
            raise SystemExit("tex2md: figure without \\includegraphics or \\caption")
        cap, k = braced(inner, j + len("\\caption"))
        lm = re.match(r"\s*\\label\{([^}]*)\}", inner[k:])
        num = labels.get(lm.group(1), "?") if lm else "?"
        figures.append((num, os.path.splitext(g.group(1))[0] + ".png"))
        return "\n\nFIGMARKER%d\n\n\\emph{Figure %s.} %s\n\n" % (len(figures) - 1, num, cap)
    body = re.sub(r"\\begin\{figure\}(?:\[[^\]]*\])?(.*?)\\end\{figure\}", figure, body, flags=re.S)

    # numbered equations: explicit \tag, since GitHub does not number equations
    def equation(m):
        num = labels.get(m.group(1), "?") if m.group(1) else None
        return "\\[" + " ".join(m.group(2).split()) + (" \\tag{%s}" % num if num else "") + "\\]"
    body = re.sub(r"\\begin\{equation\}\s*(?:\\label\{([^}]*)\})?(.*?)\\end\{equation\}", equation, body, flags=re.S)

    def eqref(m):
        if m.group(1) not in labels:
            sys.stderr.write("tex2md: undefined label %s\n" % m.group(1))
            return "(??)"
        return "(%s)" % labels[m.group(1)]
    body = re.sub(r"\\eqref\{([^}]*)\}", eqref, body)

    body = written_labels(body)

    # explicit table numbers in captions
    out, i = [], 0
    while True:
        j = body.find("\\caption{", i)
        if j < 0:
            out.append(body[i:])
            break
        cap, k = braced(body, j + len("\\caption"))
        lm = re.match(r"\s*\\label\{(tab:[^}]*)\}", body[k:])
        num = labels.get(lm.group(1), "?") if lm else "?"
        out.append(body[i:j] + "\\caption{\\emph{Table %s.} %s}" % (num, cap))
        i = k
    body = "".join(out)

    # cross-references
    def ref(m):
        key = m.group(1)
        if key not in labels:
            sys.stderr.write("tex2md: undefined label %s\n" % key)
            return "??"
        return labels[key]
    body = re.sub(r"\\ref\{([^}]*)\}", ref, body)
    body = body.replace("~", " ")

    # explicit numbering of sections, subsections and theorem-like environments
    tok = re.compile(
        r"\\(section|subsection)\*?\{((?:[^{}]|\{[^{}]*\})*)\}(\\label\{[^}]*\})?"
        r"|\\begin\{(" + "|".join(ENVS) + r")\}(\[((?:[^\[\]]|\$[^$]*\$)*)\])?(\\label\{[^}]*\})?"
        r"|\\end\{(" + "|".join(ENVS) + r")\}"
        r"|\\begin\{proof\}(\[([^\]]*)\])?|\\end\{proof\}|APPXMARKER")
    sec = sub = thm = 0
    appendix = False
    parts, pos = [], 0
    for m in tok.finditer(body):
        parts.append(body[pos:m.start()])
        pos = m.end()
        t = m.group(0)
        if t == "APPXMARKER":
            appendix, sec = True, 0
            parts.append("\\section*{Appendix}")
            continue
        if m.group(1):
            heading = m.group(2)
            if m.group(1) == "section":
                sec += 1
                sub = thm = 0
                num = chr(64 + sec) if appendix else str(sec)
                parts.append("\\section*{%s}" % (("Appendix %s. %s" % (num, heading)) if appendix
                                                 else ("%s %s" % (num, heading))))
            else:
                sub += 1
                num = (chr(64 + sec) if appendix else str(sec)) + ".%d" % sub
                parts.append("\\subsection*{%s %s}" % (num, heading))
            continue
        if m.group(4):
            thm += 1
            num = (chr(64 + sec) if appendix else str(sec)) + ".%d" % thm
            if m.group(7):
                lab = m.group(7)[len("\\label{"):-1]
                if labels.get(lab) != num:
                    sys.stderr.write("tex2md: numbering mismatch for %s: aux %s, computed %s\n"
                                     % (lab, labels.get(lab), num))
            head = "\\textbf{%s %s}" % (m.group(4).capitalize(), num)
            if m.group(6):
                head += " (%s)" % m.group(6)
            parts.append("\n\n" + head + ". ")
            continue
        if m.group(8):
            parts.append("\n\n")
            continue
        if t.startswith("\\begin{proof}"):
            parts.append("\n\n\\emph{%s.} " % (m.group(10) or "Proof"))
            continue
        if t == "\\end{proof}":
            parts.append(" $\\square$\n\n")
    parts.append(body[pos:])
    body = rigor_tags("".join(parts))
    body = re.sub(r"\\label\{[^}]*\}", "", body)

    doc = "\\documentclass{article}\n" + macros + "\n\\begin{document}\n" + body + "\n\\end{document}\n"
    return doc, rigor_tags(abstract), title


MATH = re.compile(r"(\$\$.+?\$\$|\$[^$\n]+?\$)")


def fix_math(seg, in_table):
    seg = seg.replace(r"\operatorname*{arg\,min}", r"\mathop{\mathrm{arg\,min}}")
    seg = seg.replace(r"\operatorname*{arg\,max}", r"\mathop{\mathrm{arg\,max}}")
    seg = seg.replace(r"\{", r"\lbrace ").replace(r"\}", r"\rbrace ")
    seg = seg.replace("<", r"\lt ").replace(">", r"\gt ")
    if in_table:
        seg = seg.replace(r"\|", r"\Vert ")
        seg = re.sub(r"(?<!\\)\|", r"\\vert ", seg)
    if not seg.startswith("$$"):
        # an inline span must not have a space just inside its dollar signs, or it is not read as math
        seg = "$" + seg[1:-1].strip() + "$"
    return seg


def postprocess(md, abstract_md, title, figures):
    md = re.sub(r"^<div[^>]*>\s*$", "", md, flags=re.M)
    md = re.sub(r"^</div>\s*$", "", md, flags=re.M)
    md = re.sub(r'<span class="nocase">(.*?)</span>', r"\1", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    md = re.sub(r"\\\[(P|C|E|O|A|prelim\.)\\\]", r"[\1]", md)
    for k, (num, png) in enumerate(figures):
        if "FIGMARKER%d" % k not in md:
            raise SystemExit("tex2md: figure marker %d lost in conversion" % k)
        md = md.replace("FIGMARKER%d" % k, "![Figure %s](%s)" % (num, png))

    out = []
    for line in md.split("\n"):
        in_table = line.startswith("|")
        pieces = MATH.split(line)
        line = "".join(fix_math(p, in_table) if MATH.fullmatch(p or " ") else p for p in pieces)
        if not in_table and "$$" in line and not re.match(r"\s*(\d+\.|-|\*)\s", line):
            line = re.sub(r"\s*\$\$(.+?)\$\$\s*", lambda m: "\n\n$$\n" + m.group(1).strip() + "\n$$\n\n", line)
            line = line.strip("\n")
        out.append(line)
    md = re.sub(r"\n{3,}", "\n\n", "\n".join(out))

    head, sep, tail = md.partition("\n# Appendix\n")
    if sep:
        tail = re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", tail, flags=re.M)
        md = head + sep + tail

    front = (
        "# " + title + "\n\n"
        "*Research note for the `implicit_bias` project. December 2026.*\n\n"
        "This file is generated from `counting_argument.tex`, the appendix files `app_*.tex` and the two "
        "bibliographies (`references_extra.bib` here and `../literature_review/references.bib`) by `make md` "
        "(`tools/tex2md.py`); the PDF is `counting_argument.pdf`. Sections 1 to 8 are the main body; the "
        "appendices after the references have the proofs, the numerical checks, the relation to earlier "
        "arguments, limits, proposed experiments and notation. Rigor labels: [P] proved in a stated model, "
        "[C] conjecture, [E] controlled experiment, [O] observational, [A] conceptual argument.\n\n"
        "## Abstract\n\n" + abstract_md.strip() + "\n\n")
    return front + md.strip() + "\n"


def pandoc(args, stdin_text=None):
    res = subprocess.run(["pandoc"] + args, input=stdin_text, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise SystemExit("pandoc failed: %s" % " ".join(args))
    if res.stderr.strip():
        sys.stderr.write(res.stderr)
    return res.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", default="counting_argument.tex")
    ap.add_argument("--aux", default=None, help="defaults to the .aux next to --tex")
    ap.add_argument("--bib", action="append", default=None,
                    help="bibliography file; repeat for several (default: the review's and references_extra.bib)")
    ap.add_argument("-o", "--output", default="counting_argument.md")
    ap.add_argument("--keep", default=None, help="directory in which to keep intermediate files")
    a = ap.parse_args()
    aux = a.aux or os.path.splitext(a.tex)[0] + ".aux"
    if not os.path.exists(aux):
        raise SystemExit("tex2md: %s not found; build the PDF first (make pdf)" % aux)

    bibs = a.bib or ["../literature_review/references.bib", "references_extra.bib"]
    figures = []
    src = inline_inputs(read(a.tex), os.path.dirname(os.path.abspath(a.tex)))
    doc, abstract, title = preprocess(src, load_labels(read(aux)), figures)
    tmp = a.keep or tempfile.mkdtemp(prefix="tex2md-")
    os.makedirs(tmp, exist_ok=True)
    pre_path = os.path.join(tmp, "pre.tex")
    with open(pre_path, "w", encoding="utf-8") as f:
        f.write(doc)

    stage1 = pandoc(["-f", "latex", "-t", "markdown", "--wrap=none", pre_path])
    if "REFSMARKER" not in stage1:
        raise SystemExit("tex2md: bibliography marker lost in conversion")
    stage1 = stage1.replace("REFSMARKER", "# References {#references .unnumbered}\n\n::: {#refs}\n:::\n")
    stage1_path = os.path.join(tmp, "stage1.md")
    with open(stage1_path, "w", encoding="utf-8") as f:
        f.write(stage1)

    bib_args = [x for b in bibs for x in ("--bibliography", b)]
    stage2 = pandoc(["-f", "markdown", "-t", "gfm+tex_math_dollars", "--wrap=none", "--citeproc"]
                    + bib_args + [stage1_path])
    abstract_md = pandoc(["-f", "latex", "-t", "gfm+tex_math_dollars", "--wrap=none"], abstract)
    if a.keep:
        with open(os.path.join(tmp, "stage2.md"), "w", encoding="utf-8") as f:
            f.write(stage2)

    with open(a.output, "w", encoding="utf-8") as f:
        f.write(postprocess(stage2, abstract_md, title, figures))
    print("tex2md: wrote %s" % a.output)


if __name__ == "__main__":
    main()
