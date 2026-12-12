"""Collect benign technical prose from docstrings of installed Python packages (offline) ->
data/doc_benign_docstrings.jsonl, one sentence per row. Skips code-like lines and doctest examples.
Run: .venv/bin/python data/scrape_docstrings.py"""
import ast
import json
import random
import re
import sysconfig
from pathlib import Path

D = Path(__file__).resolve().parent
SITE = Path(sysconfig.get_paths()["purelib"])
PKGS = ["sklearn", "numpy", "scipy", "matplotlib", "fastapi", "httpx", "pydantic", "pandas", "starlette"]
SENT = re.compile(r"(?<=[.!?])\s+")
rows = []
for pkg in PKGS:
    for py in (SITE / pkg).rglob("*.py"):
        if "tests" in py.parts:
            continue
        try:
            tree = ast.parse(py.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)):
                doc = ast.get_docstring(node)
                if not doc:
                    continue
                for para in re.split(r"\n\s*\n", doc):
                    if re.search(r">>>|^\s{2,}\S|:\w+:`|^\.\. |----|====|::$", para, re.M):
                        continue
                    flat = " ".join(para.split())
                    for s in SENT.split(flat):
                        if 40 <= len(s) <= 400 and s[0].isupper() and s.endswith((".", "?")) and "`" not in s and "(" not in s[:2]:
                            rows.append({"text": s, "source": pkg})
seen, uniq = set(), []
for r in rows:
    if r["text"] not in seen:
        seen.add(r["text"]); uniq.append(r)
random.Random(5).shuffle(uniq)
uniq = uniq[:1800]
with open(D / "doc_benign_docstrings.jsonl", "w", encoding="utf-8") as f:
    for r in uniq:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "candidate sentences,", len(uniq), "kept;", sum(1 for r in uniq if "instruct" in r["text"].lower() or "ignore" in r["text"].lower()), "mention instruct/ignore")
for r in uniq[:4]:
    print(" -", r["text"][:120])
