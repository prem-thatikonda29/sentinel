"""Deep-in-document test of the context-window limit.   Run from server/:  python eval/deep_eval.py

Every question targets a fact whose position in the paper we measure from the extracted text.
Each is asked three ways:
  truncated  the model sees only the first (WINDOW - 400) tokens, like an app that silently cuts
             the input to fit a small window
  retrieval  our pipeline: embed the whole paper, retrieve passages, answer from them
  full       the whole paper goes into one prompt of a long-context model (FULL_MODEL, default
             gpt-4.1-mini, which has a 1M-token window), so nothing is cut
A fact counts as found when its regex matches the answer. Outcomes: correct, declined (the model
said it was not in the text), or wrong (it answered without the fact: an unsupported answer).
Answers are saved in full so wrong ones can be reviewed by hand; regex matching can miss
legitimate rephrasings.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import llm
from extract import extract_text
from qa import DocIndex, answer
import os
os.environ.setdefault("CONTEXT_WINDOW", "3000")  # these experiments study the small-window problem
from summarize import WINDOW

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report"
BUDGET = WINDOW - 400
import os
FULL_MODEL = os.getenv("FULL_MODEL", "gpt-4.1-mini")

# (doc, question, regex that must appear in the source, regex that must appear in a correct answer)
ITEMS = [
    ("attention_is_all_you_need", "What BLEU score does the model reach on English-to-German translation?", r"28\.4 BLEU", r"28\.4"),
    ("attention_is_all_you_need", "How many warmup steps were used in the learning rate schedule?", r"warmup_steps = 4000", r"4000|4,000"),
    ("attention_is_all_you_need", "What value of label smoothing was used during training?", r"label smoothing of value", r"0\.1"),
    ("bart", "How many layers do the base model's encoder and decoder each have?", r"6 layers in the encoder and decoder", r"\b6\b|six"),
    ("bart", "For how many steps was the model pretrained?", r"train the model for 500000 steps", r"500,?000|500k"),
    ("bart", "What fraction of tokens is masked in each document for the final pretraining setup?", r"We mask 30% of tokens", r"30\s?%|30 percent|thirty"),
    ("bert", "How many parameters does BERT LARGE have?", r"Total Parameters=340M", r"340"),
    ("bert", "Which learning rates were tried for fine-tuning?", r"5e-5, 4e-5, 3e-5, and 2e-5", r"5e-5|5 ?[x×] ?10"),
    ("bert", "What batch size was used for pre-training?", r"batch size of 256 sequences", r"256"),
    ("gpt3", "How many parameters does the largest model have?", r"175", r"175"),
    ("gpt3", "What accuracy does GPT-3 reach on TriviaQA in the few-shot setting?", r"71\.2% in the few-shot", r"71\.2"),
    ("gpt3", "How large is the Common Crawl dataset after filtering?", r"570GB after", r"570"),
    ("gpt3", "What value of beta2 was used with the Adam optimizer?", r"β2 = 0\.95", r"0\.95"),
    ("t5", "What is the approximate size of the C4 dataset?", r"about 750 GB", r"750"),
    ("t5", "Which learning rate schedule is used for pre-training?", r"inverse square root schedule", r"inverse square root"),
    ("t5", "What fraction of input tokens is dropped out by the denoising objective?", r"drops out 15% of tokens", r"15\s?%|15 percent"),
]


def truncated_answer(text: str, question: str) -> str:
    ctx = llm.truncate_tokens(text, BUDGET)
    prompt = ("Answer the question using ONLY the text below. Write a complete sentence. If the text "
              "does not contain the answer, reply exactly: NOT_IN_DOCUMENT\n\n"
              f"Text:\n{ctx}\n\nQuestion: {question}\nAnswer:")
    return llm.generate(prompt, max_tokens=300)


def full_answer(text: str, question: str) -> str:
    prompt = ("Answer the question using ONLY the document below. Write a complete sentence. If the "
              "document does not contain the answer, reply exactly: NOT_IN_DOCUMENT\n\n"
              f"Document:\n{text}\n\nQuestion: {question}\nAnswer:")
    return llm.generate(prompt, max_tokens=300, model=FULL_MODEL)


def judge(out: str, ok: str) -> str:
    if "NOT_IN_DOCUMENT" in out or "does not appear to contain" in out:
        return "declined"
    return "correct" if re.search(ok, out, re.I) else "wrong"


def main():
    docs, idx, results = {}, {}, []
    for stem, q, src_pat, ok_pat in ITEMS:
        if stem not in docs:
            p = next((ROOT / "data/docs").glob(stem + ".pdf"))
            docs[stem] = extract_text(p.name, p.read_bytes())
            idx[stem] = DocIndex(docs[stem])
        text = docs[stem]
        m = re.search(src_pat, text)
        assert m, f"fact not found in source: {stem}: {src_pat}"
        pos = llm.count_tokens(text[: m.start()])
        zone = "early" if pos < BUDGET - 100 else "deep"   # margin so the fact is clearly in/out
        t_out = truncated_answer(text, q)
        r_out = answer(idx[stem], q)["answer"]
        f_out = full_answer(text, q)
        row = {"doc": stem, "question": q, "token_position": pos, "zone": zone,
               "truncated": {"answer": t_out, "outcome": judge(t_out, ok_pat)},
               "retrieval": {"answer": r_out, "outcome": judge(r_out, ok_pat)},
               "full": {"answer": f_out, "outcome": judge(f_out, ok_pat)}}
        results.append(row)
        print(f"{stem[:12]:12} pos={pos:6} {zone:5} trunc={row['truncated']['outcome']:8} rag={row['retrieval']['outcome']:8} full={row['full']['outcome']}", flush=True)

    summary = {}
    for zone in ("early", "deep"):
        rows = [r for r in results if r["zone"] == zone]
        summary[zone] = {"n": len(rows)}
        for system in ("truncated", "retrieval", "full"):
            for o in ("correct", "declined", "wrong"):
                summary[zone][f"{system}_{o}"] = sum(r[system]["outcome"] == o for r in rows)
    (OUT / "deep_results.json").write_text(json.dumps({"window": WINDOW, "budget": BUDGET, "full_model": FULL_MODEL,
                                                       "summary": summary, "items": results}, indent=2))
    print(json.dumps(summary, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    colors = {"correct": "#2f7d5b", "declined": "#b8b8b8", "wrong": "#c0504d"}
    for ax, zone in zip(axes, ("early", "deep")):
        for i, system in enumerate(("truncated", "retrieval", "full")):
            bottom = 0
            for o in ("correct", "declined", "wrong"):
                v = summary[zone][f"{system}_{o}"]
                ax.bar(i, v, bottom=bottom, color=colors[o], label=o if (zone == "early" and i == 0) else None)
                bottom += v
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Truncated", "Retrieval", "Full paper"])
        ax.set_title(f"Fact {'inside' if zone == 'early' else 'beyond'} the first window (n={summary[zone]['n']})", fontsize=9)
    axes[0].set_ylabel("Questions"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "deep_questions.png", dpi=150)


if __name__ == "__main__":
    main()
