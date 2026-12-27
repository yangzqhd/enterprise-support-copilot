"""
Eval harness for the Enterprise Support Copilot RAG system.

Structure:
1. Load eval set (question, ground_truth_answer, ground_truth_source_docs,
   optionally an expected routing strategy)
2. Run each question through a pipeline -> get (answer, retrieved_docs, context,
   [predicted_strategy])
3. Score on multiple axes:
   - Retrieval: precision@k, recall@k (did we retrieve the right docs?)
   - Faithfulness: is the answer grounded in the retrieved context? (LLM-as-judge)
   - Answer relevance: does the answer actually address the question? (LLM-as-judge)
   - Hallucination flag: binary, derived from faithfulness score
   - Router accuracy: did the router pick the expected strategy? (routed runs only)
4. Compare a baseline pipeline (no routing, everything forced through simple RAG)
   against a routed pipeline, broken out BY CATEGORY -- this is what actually
   answers "does routing help," not just "does the router look busy."
5. Log results per run (run_id, timestamp, config) so you can compare experiments
   over time -- this is your "MLflow for LLMs" story.

Swap in RAGAS (pip install ragas) once you're comfortable -- it implements steps
3-4 for you. Building it yourself first is worth doing once, so you can actually
explain the metrics in an interview instead of citing a library.
"""

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable


# ---------------------------------------------------------------------------
# 1. Eval set schema
# ---------------------------------------------------------------------------

@dataclass
class EvalExample:
    id: str
    question: str
    ground_truth_answer: str
    ground_truth_doc_ids: list[str]   # which source docs SHOULD be retrieved
    category: str                      # e.g. "billing", "technical", "multi_hop"
    difficulty: str                    # "easy" | "medium" | "hard"
    # Optional: which routing strategy SHOULD handle this query. One of:
    # "simple" | "account_lookup" | "out_of_domain" | "low_confidence"
    # (multi_hop and underspecified are tracked as v2 stretch categories --
    # label them if you want, but the v1 router won't have a branch for them yet)
    # Leave as None for eval examples you're not using to test routing.
    expected_strategy: str | None = None


def load_eval_set(path: str) -> list[EvalExample]:
    with open(path) as f:
        raw = json.load(f)
    return [EvalExample(**item) for item in raw]


# ---------------------------------------------------------------------------
# 2. Retrieval metrics (no LLM call needed -- pure set comparison)
# ---------------------------------------------------------------------------

def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = len(set(top_k) & set(relevant_ids))
    return hits / len(top_k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = len(set(top_k) & set(relevant_ids))
    return hits / len(relevant_ids)


# ---------------------------------------------------------------------------
# 3. LLM-as-judge metrics (need an LLM call -- keep prompts strict and structured)
# ---------------------------------------------------------------------------

FAITHFULNESS_PROMPT = """You are evaluating whether an AI-generated answer is faithful to (i.e., fully supported by) the provided context.

Context:
{context}

Answer:
{answer}

Instructions:
- Break the answer into individual factual claims.
- For each claim, check if it is directly supported by the context.
- Output ONLY a JSON object: {{"supported_claims": <int>, "total_claims": <int>, "unsupported_claims": [<list of unsupported claim strings>]}}
"""

RELEVANCE_PROMPT = """You are evaluating whether an AI-generated answer actually addresses the user's question.

Question:
{question}

Answer:
{answer}

Instructions:
- Rate relevance on a scale of 1-5 (5 = fully and directly addresses the question, 1 = does not address it at all).
- Output ONLY a JSON object: {{"relevance_score": <int 1-5>, "reasoning": "<one sentence>"}}
"""


def score_faithfulness(context: str, answer: str, llm_call: Callable[[str], str]) -> dict:
    prompt = FAITHFULNESS_PROMPT.format(context=context, answer=answer)
    raw = llm_call(prompt)
    result = json.loads(raw)
    total = result["total_claims"]
    supported = result["supported_claims"]
    result["faithfulness_score"] = supported / total if total > 0 else 1.0
    # result["hallucinated"] = result["faithfulness_score"] < 0.8   # threshold, tune this
    result["hallucinated"] = result["faithfulness_score"] < 1.0   # A single invented claim in a longer answer slips through iwth 0.8 as threshold
    return result


def score_relevance(question: str, answer: str, llm_call: Callable[[str], str]) -> dict:
    prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
    raw = llm_call(prompt)
    return json.loads(raw)


# ---------------------------------------------------------------------------
# 4. Run the full eval and log results
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    example_id: str
    question: str
    category: str
    answer: str
    retrieved_doc_ids: list[str]
    precision_at_5: float
    recall_at_5: float
    faithfulness_score: float
    hallucinated: bool
    relevance_score: int
    latency_seconds: float
    # Routing fields -- populated only when the pipeline returns a strategy
    expected_strategy: str | None = None
    predicted_strategy: str | None = None
    strategy_correct: bool | None = None


def run_eval(
    eval_set: list[EvalExample],
    pipeline: Callable[[str], tuple],
    llm_judge_call: Callable[[str], str],
    k: int = 5,
) -> list[EvalResult]:
    """
    pipeline: your RAG system, wrapped as a function. Takes a question, returns
        EITHER a 3-tuple (answer, retrieved_doc_ids, context) -- for a baseline
        pipeline with no routing -- OR a 4-tuple (answer, retrieved_doc_ids,
        context, predicted_strategy) -- for a routed pipeline. run_eval detects
        which shape you returned and scores routing accuracy only when a
        predicted_strategy is present.
    llm_judge_call: wraps whatever model you use as judge (can be a different,
        stronger model than your generation model, to avoid the system grading
        its own homework).
    """
    results = []
    for ex in eval_set:
        start = time.time()
        output = pipeline(ex.question)
        latency = time.time() - start

        if len(output) == 4:
            answer, retrieved_ids, context, predicted_strategy = output
        else:
            answer, retrieved_ids, context = output
            predicted_strategy = None

        p_at_k = precision_at_k(retrieved_ids, ex.ground_truth_doc_ids, k)
        r_at_k = recall_at_k(retrieved_ids, ex.ground_truth_doc_ids, k)
        faith = score_faithfulness(context, answer, llm_judge_call)
        rel = score_relevance(ex.question, answer, llm_judge_call)

        strategy_correct = None
        if predicted_strategy is not None and ex.expected_strategy is not None:
            strategy_correct = predicted_strategy == ex.expected_strategy

        results.append(EvalResult(
            example_id=ex.id,
            question=ex.question,
            category=ex.category,
            answer=answer,
            retrieved_doc_ids=retrieved_ids,
            precision_at_5=p_at_k,
            recall_at_5=r_at_k,
            faithfulness_score=faith["faithfulness_score"],
            hallucinated=faith["hallucinated"],
            relevance_score=rel["relevance_score"],
            latency_seconds=latency,
            expected_strategy=ex.expected_strategy,
            predicted_strategy=predicted_strategy,
            strategy_correct=strategy_correct,
        ))
    return results


def summarize(results: list[EvalResult]) -> dict:
    n = len(results)
    if n == 0:
        return {"n_examples": 0}
    summary = {
        "n_examples": n,
        "avg_precision_at_5": sum(r.precision_at_5 for r in results) / n,
        "avg_recall_at_5": sum(r.recall_at_5 for r in results) / n,
        "avg_faithfulness": sum(r.faithfulness_score for r in results) / n,
        "hallucination_rate": sum(r.hallucinated for r in results) / n,
        "avg_relevance": sum(r.relevance_score for r in results) / n,
        "avg_latency_seconds": sum(r.latency_seconds for r in results) / n,
    }
    router_scored = [r for r in results if r.strategy_correct is not None]
    if router_scored:
        summary["router_accuracy"] = sum(r.strategy_correct for r in router_scored) / len(router_scored)
        summary["router_n_scored"] = len(router_scored)
    return summary


def summarize_by_category(results: list[EvalResult]) -> dict[str, dict]:
    """Break summary metrics down per category (e.g. simple, multi_hop,
    out_of_domain, underspecified) -- this is what lets you see WHERE routing
    helps, rather than only whether it helps on average."""
    by_cat: dict[str, list[EvalResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
    return {cat: summarize(rs) for cat, rs in sorted(by_cat.items())}


def log_run(run_id: str, config: dict, summary: dict, log_path: str = "eval_runs.jsonl"):
    """Append-only log so you can track score changes across experiments --
    e.g. before/after adding the re-ranker, before/after hybrid search."""
    entry = {"run_id": run_id, "timestamp": time.time(), "config": config, "summary": summary}
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# 5. Baseline vs. routed comparison -- "does routing help", not just "does
#    the router run"
# ---------------------------------------------------------------------------

def compare_baseline_vs_routed(
    eval_set: list[EvalExample],
    baseline_pipeline: Callable[[str], tuple],
    routed_pipeline: Callable[[str], tuple],
    llm_judge_call: Callable[[str], str],
    k: int = 5,
    log_path: str = "eval_runs.jsonl",
) -> dict:
    """
    Runs the SAME eval set through two pipelines:
      - baseline_pipeline: everything forced through simple direct RAG,
        no routing at all (your Stage 1 pipeline, unchanged)
      - routed_pipeline: the full Stage 4 pipeline with the router in front

    Returns overall + per-category summaries for both, plus a delta table.
    This is the artifact that turns "I built a router" into "routing improved
    faithfulness by X% on multi-hop questions, at a Yx latency cost."
    """
    print(f"Running baseline (no routing) on {len(eval_set)} examples...")
    baseline_results = run_eval(eval_set, baseline_pipeline, llm_judge_call, k=k)
    baseline_overall = summarize(baseline_results)
    baseline_by_cat = summarize_by_category(baseline_results)
    log_run("baseline_no_routing", {"routing": False}, baseline_overall, log_path)

    print(f"Running routed pipeline on {len(eval_set)} examples...")
    routed_results = run_eval(eval_set, routed_pipeline, llm_judge_call, k=k)
    routed_overall = summarize(routed_results)
    routed_by_cat = summarize_by_category(routed_results)
    log_run("routed_pipeline", {"routing": True}, routed_overall, log_path)

    comparison_by_category = _build_comparison_table(baseline_by_cat, routed_by_cat)

    return {
        "baseline_overall": baseline_overall,
        "routed_overall": routed_overall,
        "baseline_by_category": baseline_by_cat,
        "routed_by_category": routed_by_cat,
        "comparison_by_category": comparison_by_category,
        "baseline_results": baseline_results,
        "routed_results": routed_results,
    }


def _build_comparison_table(baseline_by_cat: dict, routed_by_cat: dict) -> dict:
    categories = sorted(set(baseline_by_cat) | set(routed_by_cat))
    table = {}
    for cat in categories:
        b = baseline_by_cat.get(cat, {})
        r = routed_by_cat.get(cat, {})

        def delta(key):
            bv, rv = b.get(key), r.get(key)
            if bv is None or rv is None:
                return None
            return round(rv - bv, 4)

        table[cat] = {
            "n": r.get("n_examples", b.get("n_examples", 0)),
            "faithfulness_baseline": b.get("avg_faithfulness"),
            "faithfulness_routed": r.get("avg_faithfulness"),
            "faithfulness_delta": delta("avg_faithfulness"),
            "hallucination_rate_baseline": b.get("hallucination_rate"),
            "hallucination_rate_routed": r.get("hallucination_rate"),
            "hallucination_rate_delta": delta("hallucination_rate"),
            "relevance_baseline": b.get("avg_relevance"),
            "relevance_routed": r.get("avg_relevance"),
            "latency_baseline": b.get("avg_latency_seconds"),
            "latency_routed": r.get("avg_latency_seconds"),
            "latency_delta": delta("avg_latency_seconds"),
        }
    return table


def print_comparison_report(comparison: dict):
    """Human-readable console report -- run this after compare_baseline_vs_routed
    to see, category by category, whether routing actually helped."""
    print("\n" + "=" * 72)
    print("BASELINE vs. ROUTED -- OVERALL")
    print("=" * 72)
    for label, summary in [("Baseline (no routing)", comparison["baseline_overall"]),
                            ("Routed", comparison["routed_overall"])]:
        print(f"\n{label}:")
        for key, val in summary.items():
            print(f"  {key}: {val}")

    if "router_accuracy" in comparison["routed_overall"]:
        acc = comparison["routed_overall"]["router_accuracy"]
        n = comparison["routed_overall"]["router_n_scored"]
        print(f"\nRouter accuracy: {acc:.1%} (scored against {n} examples with an expected_strategy)")

    print("\n" + "=" * 72)
    print("BY CATEGORY -- where does routing actually help?")
    print("=" * 72)
    for cat, row in comparison["comparison_by_category"].items():
        print(f"\n[{cat}]  (n={row['n']})")
        print(f"  faithfulness:       {row['faithfulness_baseline']} -> {row['faithfulness_routed']}  (delta {row['faithfulness_delta']:+})" if row['faithfulness_delta'] is not None else "  faithfulness: n/a")
        print(f"  hallucination rate: {row['hallucination_rate_baseline']} -> {row['hallucination_rate_routed']}  (delta {row['hallucination_rate_delta']:+})" if row['hallucination_rate_delta'] is not None else "  hallucination rate: n/a")
        print(f"  latency (s):        {row['latency_baseline']} -> {row['latency_routed']}  (delta {row['latency_delta']:+})" if row['latency_delta'] is not None else "  latency: n/a")
    print()


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    eval_set = load_eval_set("eval_set.json")

    def my_baseline_pipeline(question: str):
        # Stage 1 pipeline, unchanged -- everything forced through simple RAG.
        # Returns a 3-tuple: no routing signal at all.
        raise NotImplementedError

    def my_routed_pipeline(question: str):
        # Stage 4 pipeline -- router classifies the query, then dispatches to
        # simple RAG / multi-hop decomposition / clarification / refusal /
        # retry-with-rewrite as appropriate.
        # Returns a 4-tuple: (answer, retrieved_doc_ids, context, predicted_strategy)
        raise NotImplementedError

    def my_llm_judge(prompt: str) -> str:
        # plug in an API call here (e.g. Claude/GPT), temperature=0,
        # and make sure the model actually returns valid JSON only
        raise NotImplementedError

    # Quick single-pipeline eval (what you'd run in Stages 1-3, before routing exists)
    # results = run_eval(eval_set, my_baseline_pipeline, my_llm_judge)
    # print(json.dumps(summarize(results), indent=2))

    # Stage 4: does routing actually help? Run both pipelines on the identical
    # eval set and compare -- this is the artifact for your resume bullet.
    comparison = compare_baseline_vs_routed(
        eval_set, my_baseline_pipeline, my_routed_pipeline, my_llm_judge,
    )
    print_comparison_report(comparison)
