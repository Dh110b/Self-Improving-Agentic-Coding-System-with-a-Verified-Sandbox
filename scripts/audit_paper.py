"""Check IEEE/paper/main.tex against the college guidelines (word counts, paragraph length, citations)."""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "IEEE/paper/main.tex")
s = path.read_text(encoding="utf-8")
ENV = r"\\begin\{(equation|align|table\*?|figure\*?|algorithm)\}.*?\\end\{\1\}"


def words(t):
    t = re.sub(ENV, "", t, flags=re.S)
    t = re.sub(r"\\(cite|ref|eqref|label)\{[^}]*\}", "", t)
    t = re.sub(r"\$[^$]*\$", "X", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", t)
    t = re.sub(r"[{}~\\]", " ", t)
    return len(t.split())


ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", s, re.S).group(1)
print("abstract words (150-200):", words(ab))
kw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", s, re.S).group(1)
print("keywords (6-8):", len([k for k in kw.split(",") if k.strip()]))
c = s[s.index(r"\section{Conclusion}"):s.index(r"\bibliographystyle")]
print("conclusion words (200-250):", words(c))
body = s[s.index(r"\section{Introduction}"):s.index(r"\bibliographystyle")]
body = re.sub(ENV, "\n\n", body, flags=re.S)
short = 0
for para in re.split(r"\n\s*\n", body):
    para = para.strip()
    if not para or para.startswith(r"\section") or para.startswith(r"\subsection"):
        continue
    n = words(para)
    if n < 105:
        short += 1
        print("  SHORT", n, "|", para[:80].replace("\n", " "))
print("paragraphs under 105 words:", short)
for lab in re.findall(r"\\label\{([^}]*)\}", s):
    k = len(re.findall(r"\\(?:ref|eqref)\{" + re.escape(lab) + r"\}", s))
    if k == 0:
        print("  NOT CITED:", lab)
keys = set(re.findall(r"@\w+\{([^,]+),", Path(path.parent / "references.bib").read_text(encoding="utf-8")))
cited = set()
for m in re.findall(r"\\cite\{([^}]*)\}", s):
    cited.update(x.strip() for x in m.split(","))
print("references in bib:", len(keys), "| cited:", len(cited), "| uncited:", sorted(keys - cited), "| missing:", sorted(cited - keys))
print("figures:", len(re.findall(r"\\begin\{figure", s)), "| tables:", len(re.findall(r"\\begin\{table", s)))
print("braces balanced:", s.count("{") - s.count(r"\{") == s.count("}") - s.count(r"\}"))
