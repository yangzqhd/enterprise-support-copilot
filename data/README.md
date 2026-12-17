# Data

Everything here except `processed/split_ids.json` is gitignored and is rebuilt by `notebooks/rag_pipeline.ipynb`.

## Source

[WixQA](https://huggingface.co/datasets/Wix/WixQA) on Hugging Face (MIT license), downloaded with the `datasets` library:

```python
from datasets import load_dataset
qa_ds = load_dataset("Wix/WixQA", "wixqa_expertwritten")   # 200 expert-written questions with gold article_ids
kb_ds = load_dataset("Wix/WixQA", "wix_kb_corpus")         # ~6,200 help-center articles
```

No login is needed. The files are cached by `datasets` (by default under `~/.cache/huggingface`), not in this folder.

## Question split: `processed/split_ids.json` (committed)

The 200 questions are split once into:

| Split | Size | Use |
|---|---|---|
| `dev` | 50 | Tuning and analysis |
| `eval` | 100 | Held out. Run once per final configuration |
| `re_ranker` | 50 | Reserved for re-ranker training/validation (Stage 3) |

The split takes the questions in dataset order: the first 50, the next 100, the last 50. It does not shuffle (the `seed` argument in the notebook's split function is unused). Each entry stores the full question record (`question`, `answer`, `article_ids`, ...), so the file is self-contained. It is committed so every reported number can be reproduced on the same questions.

## Retrieval corpus: `processed/sampled_articles.json`

A 1,757-article subset of the KB, built to keep indexing fast on an 8 GB laptop while keeping retrieval realistic:

1. **Gold articles:** every article referenced by any of the 200 questions (209 unique).
2. **Topic-matched distractors:** the topic is the article title's prefix before ":" (for example, "Wix Stores"). For each topic, sample 6 non-gold articles per gold-article reference in that topic, capped at what the topic has.
3. **Global top-up:** if some topics run short, fill the remaining count with random non-gold articles, for 1,548 distractors in total.

Sampling uses `random.Random(42)`. The function asserts that there are no duplicates and that every gold article is present.

Because gold articles make up about 12% of this corpus, retrieval is easier than on the full KB. Keep that in mind when comparing numbers.

## Vector index: `chroma_db/`

A persistent Chroma store. The collection in use is `kb_bge_small_c300_title_w_start_index`:

- `RecursiveCharacterTextSplitter`, 300 characters, 30 overlap, separators `["\n\n", "\n", ". ", " ", ""]`, `add_start_index=True`
- Article title prefixed to each chunk, title-only chunks dropped, chunks shorter than 20 characters dropped
- Embedded with `BAAI/bge-small-en-v1.5` (normalized), 25,426 chunks

Don't move or delete this folder while a notebook kernel has it open, because that corrupts the store. Use `client.delete_collection(...)` instead.

## Other files in `processed/` (generated)

| File | Contents |
|---|---|
| `k50_{dev,eval}_ranks.json` | Rank of the best-ranked gold article per question, top 50 chunks (first-gold rank) |
| `k50_{dev,eval}_gold_ranks.json` | Rank of every gold article per question, used for all-gold@k and recall@k |
| `k50_*_prefix.json` | The same, with the bge query-instruction prefix (null result) |
| `{split}_gen-..._judge-....jsonl` | Per-question evaluation results, one file per run id. The run summary is in `../eval_runs.jsonl` |
| `judge_calib_dev.json` | 25 dev answers with human faithfulness and relevance labels, used to calibrate the judge |
