"""Helpers for the experiments notebook: rank metrics, a resumable eval runner, answer summaries, judge calls."""
import json
import os
import re
import statistics
import sys
import time
from dataclasses import asdict

from . import config

if str(config.APP_ROOT) not in sys.path:
    sys.path.append(str(config.APP_ROOT))                    # eval_harness.py lives at the repo root
from eval_harness import EvalExample, EvalResult, run_eval, summarize  # noqa: E402


# ---------------- caching ----------------
def cached_json(path, compute, allow=True):
    """Load `path` if it exists; otherwise compute (when allowed) and save. Returns None when skipped."""
    if os.path.exists(path):
        return json.load(open(path))
    if not allow:
        print(f"skipped: {os.path.basename(path)} not found and computing it is disabled")
        return None
    value = compute()
    json.dump(value, open(path, "w"))
    return value


# ---------------- retrieval metrics ----------------
def gold_ranks(ranked_ids, gold):
    """1-based rank of each gold article's best chunk in `ranked_ids`, None if absent."""
    return {g: (ranked_ids.index(g) + 1 if g in ranked_ids else None) for g in gold}


def rank_metrics(gold_ranks_list, ks=(1, 3, 5, 10, 20, 50)):
    """{k: (hit@k, all-gold@k, mean recall@k)}. hit = any gold in the top k, all-gold = every gold in the top k."""
    out = {}
    for k in ks:
        found = [[v is not None and v <= k for v in gr.values()] for gr in gold_ranks_list]
        n = len(found)
        out[k] = (sum(any(f) for f in found) / n, sum(all(f) for f in found) / n,
                  sum(sum(f) / len(f) for f in found) / n)
    return out


def print_rank_table(named, ks=(1, 3, 5, 10, 20, 50)):
    """named: {label: gold_ranks_list}. Prints recall@k and all-gold@k side by side."""
    ms = {name: rank_metrics(r, ks) for name, r in named.items()}
    print(f"{'k':>4}  " + "".join(f"{'recall ' + n:>18}" for n in ms) + "".join(f"{'all-gold ' + n:>20}" for n in ms))
    for k in ks:
        print(f"{k:>4}  " + "".join(f"{ms[n][k][2]:18.1%}" for n in ms) + "".join(f"{ms[n][k][1]:20.1%}" for n in ms))


def first_rank(gr):
    return min((v for v in gr.values() if v), default=999)


def better_worse(base, new):
    """How many questions' best gold rank improved / got worse."""
    b = sum(first_rank(n) < first_rank(o) for o, n in zip(base, new))
    w = sum(first_rank(n) > first_rank(o) for o, n in zip(base, new))
    return b, w


# ---------------- answer evaluation ----------------
def is_bare_refusal(a):
    m = re.match(r"\s*i don'?t know\.?\s*(.*)", a, re.I | re.S)
    return bool(m) and len(m.group(1).strip()) < 5


def is_hedged(a):
    return bool(re.search(r"i don'?t know", a, re.I)) and not is_bare_refusal(a)


def answer_summary(results):
    """Harness summary plus refusal split and faithfulness on non-refusals (the judge scores bare refusals
    inconsistently, so they are excluded). unsupported_rate_answered = share with ANY unsupported claim."""
    n = len(results)
    answered = [r for r in results if not is_bare_refusal(r.answer)]
    m = max(len(answered), 1)
    s = summarize(results)
    s.update({
        "bare_refusal_rate": (n - len(answered)) / n,
        "hedged_answer_rate": sum(is_hedged(r.answer) for r in results) / n,
        "faithfulness_answered": sum(r.faithfulness_score for r in answered) / m,
        "unsupported_rate_answered": sum(r.faithfulness_score < 1 for r in answered) / m,
        "median_latency_seconds": statistics.median(r.latency_seconds for r in results),
    })
    return s


def load_results(path):
    return [EvalResult(**json.loads(line)) for line in open(path)]


def run_eval_resumable(examples, pipeline, judge, k, path, allow=True):
    """run_eval one question at a time, appending each result to `path`; skips questions already saved and stops
    on a quota error. With allow=False it only loads what is saved."""
    done = {r.example_id: r for r in load_results(path)} if os.path.exists(path) else {}
    for ex in examples:
        if ex.id in done or not allow:
            continue
        try:
            res = run_eval([ex], pipeline, judge, k=k)[0]
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                print(f"quota hit at {ex.id}; {len(done)} saved. Re-run later to resume.")
                break
            print(f"failed {ex.id}: {type(e).__name__}: {str(e)[:150]}")
            continue
        done[ex.id] = res
        with open(path, "a") as f:
            f.write(json.dumps(asdict(res)) + "\n")
    missing = [ex.id for ex in examples if ex.id not in done]
    if missing:
        print(f"{os.path.basename(path)}: {len(missing)} of {len(examples)} questions not evaluated yet")
    return [done[ex.id] for ex in examples if ex.id in done]


def make_judge_call(judge_llm, min_interval_s=4.5):
    """Judge wrapper for the harness: throttled (free-tier RPM), refuses truncated replies, strips code fences."""
    last = [0.0]

    def call(prompt):
        wait = min_interval_s - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.time()
        r = judge_llm.invoke(prompt)
        if r.response_metadata.get("finish_reason") == "length":
            raise ValueError("judge output truncated; raise max_tokens or lower reasoning effort")
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", r.content.strip())

    return call


def examples_from_qa(qa, expected_strategy=None, category="wixqa"):
    import hashlib
    return [EvalExample(id=hashlib.md5(q["question"].encode()).hexdigest()[:8], question=q["question"],
                        ground_truth_answer=q["answer"], ground_truth_doc_ids=q["article_ids"],
                        category=category, difficulty="unknown", expected_strategy=expected_strategy) for q in qa]
