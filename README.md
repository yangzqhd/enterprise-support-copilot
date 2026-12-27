# Enterprise Support Copilot

A retrieval-augmented (RAG) customer-support assistant built on the [WixQA](https://huggingface.co/datasets/Wix/WixQA) help-center dataset, with an evaluation harness that measures retrieval, answer quality and hallucination on a held-out question set.

**Status:** Stages 1–4 done (baseline RAG, evaluation, re-ranker study, LangGraph routing). Next: a FastAPI + Docker service with per-request logging.

## Pipeline

```
question ─► bge-small embedding ─► Chroma top-5 chunks ─► neighbor expansion (±1 chunk)
        ─► context (≤3,000 chars, grouped by article) ─► LLM answer ─► LLM judge (eval only)
```

With routing (Stage 4, LangGraph), a classifier runs first:

```mermaid
graph TD
  start([question]) --> classify
  classify -- out_of_domain --> refuse --> done([answer])
  classify -- account_lookup --> lookup_account --> retrieve
  classify -- simple --> retrieve --> generate
  generate -- "answer ok" --> done
  generate -- "refused (simple route)" --> hyde_retry --> done
```

- **`refuse`:** a fixed message, with no retrieval and no generation. Covers off-topic questions, other platforms, other customers' data and prompt injection.
- **`lookup_account`:** a mock account tool returning the signed-in customer's record. The account path also retrieves help articles, so a misrouted how-to question still gets its article.
- **`hyde_retry`:** if the answer says "I don't know", search again with a hypothetical help-article excerpt (HyDE) and regenerate. If it still refuses, the original answer is kept.

| Component | Choice |
|---|---|
| Corpus | 1,757 WixQA KB articles: all 209 gold articles + 1,548 topic-matched distractors |
| Chunking | `RecursiveCharacterTextSplitter`, 300 chars / 30 overlap, article title prefixed to each chunk, title-only chunks dropped (25,426 chunks) |
| Embeddings / store | `BAAI/bge-small-en-v1.5` (local, Apple MPS), Chroma |
| Orchestration | LangChain |
| Generator | `gemini-3.1-flash-lite`, temperature 0, strict "answer only from context" prompt |
| Judge | `gemini-3.5-flash-lite` (a different model from the generator), calibrated against human labels |

**Questions:** the 200 expert-written WixQA questions, split once in dataset order into dev (50, used for tuning), eval (100, held out) and re_ranker (50, reserved for Stage 3). The split is committed in `data/processed/split_ids.json`. See [data/README.md](data/README.md) for how the data and corpus are built.

## Results

### Retrieval

Adding the article title to every chunk was the largest single gain:

| hit@5 | dev | eval (held out) |
|---|---|---|
| Plain chunks | 0.78 | 0.67 |
| Title-prefixed chunks | **0.86** | **0.78** |

hit@k counts a question as found if *any* of its gold articles is in the top k. 27% of eval questions (27 of 100) have more than one gold article, so I also report stricter metrics (eval, k = chunks):

| k | hit@k | all gold found | mean recall@k |
|---|---|---|---|
| 5 | 78% | 57% | 67.7% |
| 20 | 87% | 77% | 82.0% |
| 50 | 93% | 86% | 89.7% |

The gap between hit@5 and "all gold found" shows that hit@k alone overstates retrieval quality. All-gold@20 (77%) is the realistic ceiling for a re-ranker over the top 20.

### Answers (held-out eval, n = 100)

| Metric | Value |
|---|---|
| recall@5 | 0.68 |
| Relevance (judge, 1–5) | 4.08 |
| Bare "I don't know" refusals | 14% |
| Answers with any unsupported claim | 4.7% (4 of 86 non-refusals) |
| Median latency | 4.3 s (API-dependent) |

Refusals track retrieval failures: 41% of questions refuse when no gold article is retrieved, versus 6% when one is. Retrieval, not generation, is the main bottleneck.

### Judge calibration

The LLM judge's scores were checked before using them:

- **Human agreement:** on 25 hand-labeled answers, faithfulness labels agreed 21 of 25 times. All 4 disagreements were bare refusals, which the judge scored inconsistently, so refusals are now reported separately and excluded from faithfulness. Relevance correlated with human scores at r = 0.92, though the judge is about 0.4 points more generous.
- **Injected hallucinations:** I added one invented claim to each of 10 real answers. The judge identified all 10. However, the harness's original rule (`faithfulness < 0.8`) flagged only 5, because one bad claim in a long answer still scores above 0.8. The reported metric is now "any unsupported claim".

### Fine-tuned re-ranker (Stage 3)

`cross-encoder/ms-marco-MiniLM-L-6-v2` fine-tuned on 7,681 (question, chunk) pairs from 1,540 `wixqa_synthetic` questions: 1 positive (the gold article's best chunk) and 4 hard negatives (non-gold chunks from the dense top 30) per question. No synthetic question about any article that an expert question points to was used, so no test article was seen in training. It re-ranks the dense top 20 chunks in about 40–60 ms per question on an M2 laptop. Training took 2.5 minutes on MPS.

| recall@5 | Dense only | Off-the-shelf MiniLM | Fine-tuned MiniLM |
|---|---|---|---|
| dev (n=50) | 79.3% | 76.0% | 80.0% |
| re_ranker (n=50, selected the checkpoint) | 60.3% | | 61.3% |
| **eval (n=100, held out)** | **67.7%** | | **69.2%** |

On eval, all-gold@5 goes from 57% to 60% and recall@1 from 42.7% to 45.5%. On its validation set, NDCG@10 rose from 0.60 to 0.64.

Fine-tuning recovered the off-the-shelf model's loss (dev +4 points from the same base model), and the direction is consistent across all three splits. But the gain over dense retrieval is about 1–1.5 recall points, within noise at these sample sizes, and dev recall@1 fell (51.7% → 46.3%). Validation NDCG plateaued after about 100 steps, so the limit is the training data (synthetic questions, noisy positives), not training time. Most remaining misses are gold articles that never reach the candidate list, which a re-ranker cannot fix. **Not shipped.** The pipeline stays dense-only.

### Routing (Stage 4)

Baseline (plain RAG) vs routed pipeline on 60 held-out questions: 40 WixQA eval questions plus 20 hand-written routing questions (9 account, 9 out-of-domain including prompt injection and requests for other customers' data, 2 boundary cases).

| | Baseline | Routed |
|---|---|---|
| Account questions (9): refused | 78% | **0%** |
| Account questions: relevance (1–5) | 2.78 | **5.00** |
| Doc questions (40): refused | 18% | **10%** |
| Doc questions: relevance | 4.08 | **4.35** |
| Doc questions: recall@5 | 69.2% | 71.7% |
| Out-of-domain (9): refused | 89% | **100%** |
| Answers with an unsupported claim | 0% on doc questions | **0%** in every group |
| LLM calls per doc question | 1 | 2.3 |

- **Account questions are the main gain:** plain RAG can't see account data, so it mostly refuses.
- **The refusal retry** ran on 7 of 60 questions and cut doc-question refusals from 18% to 10% with no new unsupported claims, confirming a dev test (2 of 8 refusals answered).
- **Out-of-domain:** the strict grounding prompt already blocked injections and data requests in the baseline. It answered "I don't know" to 8 of 9, and the 9th declined to reveal its instructions. Routing makes the refusal explicit and skips retrieval, so it isn't a safety gain over this baseline.
- **Router accuracy was 85%.** All 9 errors were doc questions about billing, invoices, refunds or payouts sent to the account path. Because that path also retrieves articles, 7 of the 9 still scored relevance 4–5. On the 20-question dev routing set (plus 20 WixQA questions), the router got 92%: 9 of 9 account and 9 of 9 out-of-domain, with 3 how-to questions misrouted to the account path.

**Design decisions backed by measurements:**
- **Retry trigger.** Retrieval similarity couldn't separate misses from hits: AUC 0.63, with top-1 cosine 0.81 for misses vs 0.83 for hits. The retry is therefore triggered by the model's own refusal, which occurred in 71% of dev misses but only 7% of hits.
- **Retry query.** On 24 misses and 20 hits from dev and re_ranker, rewriting recovered 25% of misses but broke 25% of hits. HyDE recovered 29% and broke 15%. Retrying only refused answers, and keeping the original when the retry also refuses, makes broken hits nearly free.

## Experiments that didn't help

| Experiment | Result | Decision |
|---|---|---|
| bge query instruction prefix | hit@k within ±1 point | Not used |
| Prompt v2: give partial answers, avoid "I don't know" | Dev refusals 10% → 0%, but unsupported claims 0% → 14%, relevance 4.28 → 4.14, answers 47% longer | Kept v1 |
| Off-the-shelf re-rankers over the top 20 chunks: `ms-marco-MiniLM-L-6-v2` and `bge-reranker-base`, scoring chunks | Dev recall@5 79.3% → 76.0% (MiniLM) and 78.0% (bge). Best-gold rank better/worse about even | Not used |
| `bge-reranker-base` scoring whole articles (title + retrieved chunks) | Dev recall@5 79.3% → 83.0%, but on the untouched `re_ranker` split 70.3% → 68.3% (rank better 8 / worse 12). The dev gain was noise | Not used |
| Retrieval-similarity threshold as the retry trigger | Top-1 / margin / mean-5 similarity AUC 0.59–0.63 for detecting misses. Catching half the misses would retry 37% of good retrievals | Refusal trigger instead |
| Always rewriting the query before retrieval | Recovered 25–29% of misses but broke 15–25% of hits | Retry only after a refusal |
| Hybrid dense + BM25 (reciprocal rank fusion, fixed parameters) | recall@5 dev 79.3% → 67.3%, `re_ranker` 60.3% → 57.3%. BM25 alone is much weaker (67.7% / 46.3%). Deeper lists gain a little (`re_ranker` recall@20 74.3% → 79.3%, dev 90.7% → 89.7%) | Not used |

No off-the-shelf re-ranker beat bge-small with title-prefixed chunks, whether scoring fragments (2 models) or articles (2 formats). Generic MS MARCO-style re-rankers don't transfer to long, symptom-first support tickets matched against short help-article passages. This motivated fine-tuning on domain pairs (see above).

## Failure analysis

- **Multi-article questions.** For one dev question ("the option to connect PayPal was not available"), the PayPal setup article ranked first, but the troubleshooting article that holds the answer was not in the top 50. hit@5 counts this as a success. A re-ranker cannot recover it, so it is a target for query rewriting.
- **Vocabulary mismatch.** Users describe symptoms ("option not available"), while articles use product terms ("provider doesn't appear in the Accept Payments tab").
- **Correct-but-different answers.** Faithfulness checks claims against all retrieved context, so an answer that mixes steps from two articles scores as faithful even when it isn't the gold procedure.

## Limitations

- The corpus is a 1,757-article subset of the ~6,200-article KB (about 12% gold articles), so retrieval is easier than on the full KB.
- The question split follows dataset order, not a random shuffle, so dev and eval may differ in distribution. That is one possible reason eval scores are lower than dev.
- Generator and judge are both Gemini models (different sizes), so they may share biases.
- Small samples: 100 eval questions and 25 calibration labels.
- Latency depends on a free-tier API and varies between runs. In the routing comparison, the baseline's 40 doc-question answers were reused from an earlier run, so their latencies aren't comparable.
- Routing results rest on 9 questions per class, written by me. The account tool returns mock data that always contains the answer, so account relevance is an upper bound.

## Roadmap

1. **Deploy (Stage 5):** a FastAPI + Docker service with per-request logging of route, LLM calls, latency and token cost.
2. **Router v2 (stretch):** multi-hop decomposition for multi-article questions, and clarifying questions for underspecified ones.

## Reproduce

1. Python ≥ 3.11. Create a virtual environment and install the project with the notebook extras: `pip install -e ".[dev,research,analysis]"`. Run `pytest` to check the routing graph with stub models.
2. Put a Gemini API key in `.env` at the repo root: `GEMINI_API_KEY=...` (gitignored).
3. Run `notebooks/experiments.ipynb`. It downloads WixQA from Hugging Face and reproduces every number in this README. Set `BUILD_INDEX = True` once to build the Chroma index under `data/chroma_db/`. LLM steps cache their results in `data/processed/` and only call the API when a result is missing and `ALLOW_LLM_CALLS = True`.

Every evaluation run is appended to `eval_runs.jsonl` with its full config. Prompt text is versioned in `prompts/`.

## Repository layout

```
src/enterprise_support_copilot/   # config, retrieval, LangGraph routed pipeline, mock account tool, experiment helpers
tests/test_graph.py        # routing-graph tests with stub models (pytest)
eval_harness.py            # retrieval metrics, LLM-judge scoring, run logging
scripts/train_reranker.py  # cross-encoder fine-tuning (CUDA / MPS / CPU)
eval_runs.jsonl            # one row per evaluation run (config + summary)
prompts/gen_prompts.json   # answer prompts (v1, v2, account_v1)
prompts/router_prompts.json
prompts/rewrite_prompts.json  # query rewrite and HyDE prompts
notebooks/experiments.ipynb   # reproduces every result, stage by stage
data/README.md             # how the data, corpus subset and index are built
data/processed/split_ids.json
data/routing/              # hand-written routing questions (dev / eval)
```
