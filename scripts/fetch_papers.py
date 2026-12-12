"""Download the five evaluation papers from arXiv and extract their text.

The papers are not included in this repository because arXiv's licence does not allow
redistribution. Run from the repository root:

    qna-app/.venv/bin/python scripts/fetch_papers.py
"""
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qna-app" / "server"))
from extract import extract_text  # noqa: E402

PAPERS = {
    "attention_is_all_you_need": "1706.03762v7",
    "bart": "1910.13461v1",
    "bert": "1810.04805v2",
    "gpt3": "2005.14165v4",
    "t5": "1910.10683v4",
}
PDFS = ROOT / "qna-app" / "data" / "docs"
TEXT = ROOT / "gateway" / "data" / "papers_text"

PDFS.mkdir(parents=True, exist_ok=True)
TEXT.mkdir(parents=True, exist_ok=True)
for name, arxiv_id in PAPERS.items():
    pdf = PDFS / f"{name}.pdf"
    if not pdf.exists():
        r = httpx.get(f"https://arxiv.org/pdf/{arxiv_id}", follow_redirects=True, timeout=120)
        r.raise_for_status()
        pdf.write_bytes(r.content)
        time.sleep(3)  # be polite to arXiv
    text = extract_text(pdf.name, pdf.read_bytes())
    (TEXT / f"{name}.txt").write_text(text, encoding="utf-8")
    print(f"{name:28} {len(text):,} characters")
