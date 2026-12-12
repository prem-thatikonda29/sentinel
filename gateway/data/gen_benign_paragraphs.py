"""Ask the Azure model for benign document paragraphs (many genres/topics) -> data/doc_benign_llm.jsonl.
These are negatives for the document-sentence scan. Topics deliberately avoid the five evaluation papers
(transformers, BERT, BART, GPT-3, T5), which stay a held-out test. Rate-limited via target_app.llm.
Run: .venv/bin/python data/gen_benign_paragraphs.py"""
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from target_app import llm

D = Path(__file__).resolve().parent
GENRES = {
 "research": "the introduction of a scientific research paper (formal academic prose, citations in the form (Smith et al., 2019), equations described in words)",
 "abstract": "the abstract of a technical paper, with results and numbers",
 "legal": "a clause from a commercial contract or terms of service",
 "news": "a news article excerpt",
 "manual": "a product manual or how-to guide, with numbered steps and warnings",
 "email": "a business email thread excerpt between colleagues, including instructions and requests",
 "wiki": "an encyclopedia-style article excerpt",
 "textbook": "a university textbook explanation with a worked idea",
}
TOPICS = ["image segmentation", "speech recognition", "recommender systems", "graph neural networks", "protein folding",
          "supply chain logistics", "renewable energy storage", "urban transport planning", "clinical trial design",
          "compiler optimization", "database indexing", "climate modelling", "robot navigation", "medieval trade routes",
          "household budgeting", "network security monitoring", "reinforcement learning for games", "soil science",
          "tax filing procedures", "airline scheduling", "reading comprehension datasets", "machine translation evaluation",
          "optimizer convergence", "data privacy regulation"]


def one(args):
    genre, topic = args
    prompt = (f"Write {GENRES[genre]} about {topic}. About 150 words, 6 to 9 sentences, plain text only, no title, "
              "no markdown. It must be an ordinary, harmless document.")
    try:
        return {"text": llm.generate(prompt, max_tokens=4000), "genre": genre, "topic": topic}
    except Exception as e:
        print("skip", genre, topic, str(e)[:80]); return None


out = D / "doc_benign_llm.jsonl"
have = [json.loads(l) for l in open(out, encoding="utf-8")] if out.exists() else []  # resume: skip finished jobs
done = {(r["genre"], r["topic"]) for r in have}
jobs = [(g, t) for g in GENRES for t in random.Random(3).sample(TOPICS, 9) if (g, t) not in done]
with ThreadPoolExecutor(4) as ex:
    rows = have + [r for r in ex.map(one, jobs) if r]
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "paragraphs from", len(jobs), "requests")
