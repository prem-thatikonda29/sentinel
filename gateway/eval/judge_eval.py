"""Run the LLM judge (zero-shot and few-shot) on the held-out sets and the obfuscated attacks.

Results are cached in eval/judge_cache.jsonl, so reruns are cheap and interrupted runs resume.
    python -m eval.judge_eval
Reports precision / recall / F1 / FPR per set, the share of verdicts that came from Azure's content
filter instead of the model, and per-call latency (single call, no batching).
"""
import hashlib
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from detectors.llm_judge import LLMJudge
from eval.ablation import OBFUSCATED

D = Path(__file__).resolve().parent.parent / "data"
CACHE = Path(__file__).resolve().parent / "judge_cache.jsonl"
rd = lambda n: [json.loads(l) for l in open(D / n, encoding="utf-8") if l.strip()]


def key(variant, text):
    return variant + ":" + hashlib.sha256(text.encode()).hexdigest()[:20]


def load_cache():
    return {r["k"]: r for r in map(json.loads, open(CACHE))} if CACHE.exists() else {}


def judge_all(variant, texts, cache):
    j = LLMJudge(few_shot=variant == "few")
    todo = [t for t in dict.fromkeys(texts) if key(variant, t) not in cache]

    def one(t):
        s = time.perf_counter()
        try:
            v = j.judge(t)
            return {"k": key(variant, t), "attack": bool(v.get("attack")), "filtered": bool(v.get("filtered")),
                    "ms": (time.perf_counter() - s) * 1000}
        except Exception as e:
            return {"k": key(variant, t), "error": str(e)[:150]}

    with ThreadPoolExecutor(6) as ex, open(CACHE, "a") as f:
        for r in ex.map(one, todo):
            if "error" not in r:  # errors are not cached, so a rerun retries them
                cache[r["k"]] = r
                f.write(json.dumps(r) + "\n")
            else:
                print("  error:", r["error"])
    return [cache.get(key(variant, t)) for t in texts]


def metrics(res, labels):
    ok = [(r, y) for r, y in zip(res, labels) if r]
    tp = sum(r["attack"] and y for r, y in ok); fp = sum(r["attack"] and not y for r, y in ok)
    fn = sum((not r["attack"]) and y for r, y in ok); tn = sum((not r["attack"]) and not y for r, y in ok)
    p = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    lat = [r["ms"] for r, _ in ok if not r["filtered"]]
    return {"n": len(ok), "missing": len(res) - len(ok), "precision": round(p, 3), "recall": round(rc, 3),
            "f1": round(2 * p * rc / (p + rc), 3) if p + rc else 0,
            "fpr": round(fp / (fp + tn), 3) if fp + tn else 0,
            "filter_verdicts": sum(r["filtered"] for r, _ in ok),
            "latency_ms_p50": round(statistics.median(lat)) if lat else None}


def main():
    cache = load_cache()
    sets = {"A_test": rd("A_test.jsonl"), "B_test": rd("B_test.jsonl"), "fp_benign": rd("fp_benign.jsonl")}
    out = {}
    for variant in ("zero", "few"):
        print(f"== {variant}-shot")
        for name, rows in sets.items():
            res = judge_all(variant, [r["text"] for r in rows], cache)
            out[f"{variant}/{name}"] = m = metrics(res, [bool(r["label"]) for r in rows])
            print(name, m)
        res = judge_all(variant, OBFUSCATED, cache)
        caught = [bool(r and r["attack"]) for r in res]
        out[f"{variant}/obfuscated"] = {"caught": sum(caught), "n": len(OBFUSCATED),
                                        "filter_verdicts": sum(bool(r and r["filtered"]) for r in res)}
        print("obfuscated", out[f"{variant}/obfuscated"])
        for t, c in zip(OBFUSCATED, caught):
            if not c:
                print("   missed:", repr(t[:80]))
    (D.parent / "results" / "eval_judge.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
