"""Evaluation harness. Run from server/:  python eval/run_eval.py

Reads  data/docs/*.{pdf,txt}  and  data/reference_summaries/<doc-stem>.txt  (manual summaries),
and writes results to  report/results.json  plus plots in  report/.

Experiments:
  1. ROUGE of short/detailed BART summaries vs. manual summaries
  2. Prompt-structure comparison (ROUGE vs. manual)
  3. Context-window test: truncated vs. map-reduce summary on long docs
  4. Hallucination check: summary sentences whose content words are not supported by the source
  5. Q&A on answerable + unanswerable questions from data/questions.json
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rouge_score import rouge_scorer

from extract import extract_text
import llm
from qa import DocIndex, answer
import os
os.environ.setdefault("CONTEXT_WINDOW", "3000")  # these experiments study the small-window problem
from summarize import PROMPTS, WINDOW, summarize, summarize_truncated

ROOT = Path(__file__).resolve().parents[2]
DOCS, REFS, OUT = ROOT / "data/docs", ROOT / "data/reference_summaries", ROOT / "report"
OUT.mkdir(exist_ok=True)
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
STOP = set("the a an of and or to in on for with is are was were be by as at that this it from which we our".split())


def rouge(pred: str, ref: str) -> dict:
    s = scorer.score(ref, pred)
    return {k: round(v.fmeasure, 3) for k, v in s.items()}


def unsupported_sentences(summary: str, source: str, threshold: float = 0.6) -> list[str]:
    """Flag summary sentences where <threshold of content words appear in the source (heuristic)."""
    src_words = set(re.findall(r"[a-z0-9]+", source.lower()))
    flagged = []
    for sent in re.split(r"(?<=[.!?])\s+", summary):
        words = [w for w in re.findall(r"[a-z0-9]+", sent.lower()) if w not in STOP and len(w) > 2]
        if words and sum(w in src_words for w in words) / len(words) < threshold:
            flagged.append(sent)
    return flagged


def qa_only():
    """Recompute only the Q&A section of an existing results.json (after retrieval changes)."""
    results = json.loads((OUT / "results.json").read_text())
    questions = json.loads((ROOT / "data/questions.json").read_text())
    for stem, r in results.items():
        f = next(p for p in DOCS.glob(stem + ".*"))
        idx = DocIndex(extract_text(f.name, f.read_bytes()))
        r["qa"] = []
        for q in questions.get(stem, []):
            a = answer(idx, q["q"])
            r["qa"].append({"q": q["q"], "answerable": q["answerable"], "expected": q.get("expected"),
                            "answer": a["answer"], "grounded": a["grounded"], "sim": round(a["top_similarity"], 3)})
        print("qa done:", stem, flush=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


def main():
    if "--qa-only" in sys.argv:
        return qa_only()
    files = sorted(p for p in DOCS.glob("*") if p.suffix.lower() in (".pdf", ".txt"))
    assert files, f"Put at least 5 documents in {DOCS}"
    qfile = ROOT / "data/questions.json"
    questions = json.loads(qfile.read_text()) if qfile.exists() else {}
    results = {}
    for f in files:
        text = extract_text(f.name, f.read_bytes())
        ref_path = REFS / f"{f.stem}.txt"
        ref = ref_path.read_text() if ref_path.exists() else None
        r = {"tokens": llm.count_tokens(text), "words": len(text.split())}
        print(f"== {f.name}: {r['tokens']} tokens", flush=True)

        # 1 + 4: summaries, ROUGE, unsupported content
        for mode in ("short", "detailed"):
            s = summarize(text, mode)
            r[mode] = {"summary": s["summary"], "chunks": s["chunks"],
                       "unsupported": unsupported_sentences(s["summary"], text)}
            if ref:
                r[mode]["rouge"] = rouge(s["summary"], ref)

        # 3: context window: naive truncation to the working window vs map-reduce
        naive = summarize_truncated(text)
        r["context_test"] = {"window": WINDOW, "naive_first_window_summary": naive,
                             "fraction_seen": round(min(1, (WINDOW - 400) / r["tokens"]), 3)}
        if ref:
            r["context_test"]["naive_rouge"] = rouge(naive, ref)
            r["context_test"]["mapreduce_rouge"] = r["short"]["rouge"]
        r["context_test"]["naive_unsupported"] = unsupported_sentences(naive, text)

        # 2: prompt structures
        r["prompts"] = {}
        for v in PROMPTS:
            out = summarize(text, "short", prompt=PROMPTS[v])["summary"]
            r["prompts"][v] = {"summary": out, **({"rouge": rouge(out, ref)} if ref else {})}

        # 5: Q&A
        qs = questions.get(f.stem, [])
        if qs:
            idx = DocIndex(text)
            r["qa"] = []
            for q in qs:
                a = answer(idx, q["q"])
                r["qa"].append({"q": q["q"], "answerable": q["answerable"], "expected": q.get("expected"),
                                "answer": a["answer"], "grounded": a["grounded"],
                                "sim": round(a["top_similarity"], 3)})
        results[f.stem] = r

    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    make_plots(results)
    print("Wrote", OUT / "results.json")


def make_plots(results: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n, r in results.items() if "rouge" in r["short"]]
    if names:
        fig, ax = plt.subplots(figsize=(8, 4))
        w = 0.35
        xs = range(len(names))
        ax.bar([x - w / 2 for x in xs], [results[n]["context_test"]["naive_rouge"]["rougeL"] for n in names],
               w, label="Truncated (first window only)")
        ax.bar([x + w / 2 for x in xs], [results[n]["short"]["rouge"]["rougeL"] for n in names],
               w, label="Map-reduce (all chunks)")
        ax.set_xticks(list(xs)); ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel("ROUGE-L vs manual summary"); ax.legend(); ax.set_title("Effect of context-window limit")
        fig.tight_layout(); fig.savefig(OUT / "context_window.png", dpi=150)

    variants = list(PROMPTS)
    avg = []
    for v in variants:
        vals = [r["prompts"][v]["rouge"]["rougeL"] for r in results.values() if "rouge" in r["prompts"][v]]
        avg.append(sum(vals) / len(vals) if vals else 0)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(variants, avg); ax.set_ylabel("mean ROUGE-L"); ax.set_title("Prompt structure comparison ")
    fig.tight_layout(); fig.savefig(OUT / "prompt_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
