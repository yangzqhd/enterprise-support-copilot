# Enterprise Support Copilot

A retrieval-augmented (RAG) customer-support assistant built on the [WixQA](https://huggingface.co/datasets/Wix/WixQA) help-center dataset, with an evaluation harness that measures retrieval, answer quality and hallucination on a held-out question set.

**Status:** Stages 1–2 done (baseline RAG and evaluation). Next: a fine-tuned re-ranker.

## Pipeline

```
question ─► bge-small embedding ─► Chroma top-5 chunks ─► neighbor expansion (±1 chunk)
        ─► context (≤3,000 chars, grouped by article) ─► LLM answer ─► LLM judge (eval only)
```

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
| Title-prefixed chunks | **0.86** | **0.79** |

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

## Experiments that didn't help

| Experiment | Result | Decision |
|---|---|---|
| bge query instruction prefix | hit@k within ±1 point | Not used |
| Prompt v2: give partial answers, avoid "I don't know" | Dev refusals 10% → 0%, but unsupported claims 0% → 14%, relevance 4.28 → 4.14, answers 47% longer | Kept v1 |

## Failure analysis

- **Multi-article questions.** For one dev question ("the option to connect PayPal was not available"), the PayPal setup article ranked first, but the troubleshooting article that holds the answer was not in the top 50. hit@5 counts this as a success. A re-ranker cannot recover it, so it is a target for query rewriting.
- **Vocabulary mismatch.** Users describe symptoms ("option not available"), while articles use product terms ("provider doesn't appear in the Accept Payments tab").
- **Correct-but-different answers.** Faithfulness checks claims against all retrieved context, so an answer that mixes steps from two articles scores as faithful even when it isn't the gold procedure.

## Limitations

- The corpus is a 1,757-article subset of the ~6,200-article KB (about 12% gold articles), so retrieval is easier than on the full KB.
- The question split follows dataset order, not a random shuffle, so dev and eval may differ in distribution. That is one possible reason eval scores are lower than dev.
- Generator and judge are both Gemini models (different sizes), so they may share biases.
- Small samples: 100 eval questions and 25 calibration labels.
- Latency depends on a free-tier API and varies between runs.

## Roadmap

1. **Re-ranker:** fine-tune a cross-encoder (`ms-marco-MiniLM`) and compare it with the off-the-shelf model on held-out questions.
2. **Routing (LangGraph):** route direct RAG, account lookups and out-of-domain questions differently, and retry with a rewritten query when retrieval confidence is low.
3. **Deploy:** FastAPI + Docker with per-request logging of latency, cost and quality.

## Reproduce

1. Python ≥ 3.11. Create a virtual environment and install the project with the notebook extras: `pip install -e ".[dev,analysis]"`.
2. Put a Gemini API key in `.env` at the repo root: `GEMINI_API_KEY=...` (gitignored).
3. Run `notebooks/rag_pipeline.ipynb`. It downloads WixQA from Hugging Face, builds the Chroma index under `data/chroma_db/`, and writes per-question results to `data/processed/`.

Every evaluation run is appended to `eval_runs.jsonl` with its full config. Prompt text is versioned in `prompts/gen_prompts.json`.

## Repository layout

```
eval_harness.py            # retrieval metrics, LLM-judge scoring, run logging
eval_runs.jsonl            # one row per evaluation run (config + summary)
prompts/gen_prompts.json   # generator prompts, by version
notebooks/rag_pipeline.ipynb
data/README.md             # how the data, corpus subset and index are built
data/processed/split_ids.json
```
