"""Fine-tune a cross-encoder re-ranker on WixQA (question, chunk) pairs.

Inputs (built by the "Stage 3, step 2" cell in notebooks/rag_pipeline.ipynb):
    data/processed/reranker_train.jsonl        {"query", "passage", "label"} per line
    data/processed/reranker_val_samples.json   [{"query", "positive": [...], "documents": [...]}]

Runs on CUDA (Colab), Apple MPS or CPU. The data is small (~8k pairs), so a laptop is enough.

    python scripts/train_reranker.py                       # defaults below
    python scripts/train_reranker.py --epochs 1 --max-steps 5   # smoke test
"""
import argparse
import json

import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--train", default="data/processed/reranker_train.jsonl")
    p.add_argument("--val", default="data/processed/reranker_val_samples.json")
    p.add_argument("--out", default="models/reranker-minilm-wixqa")   # models/ is gitignored
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=256)   # question + 300-char chunk fits easily
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    rows = [json.loads(line) for line in open(a.train)]
    train_ds = Dataset.from_list(rows).select_columns(["query", "passage", "label"])
    val_samples = json.load(open(a.val))
    print(f"device={device} | train pairs={len(train_ds)} | val questions={len(val_samples)}")

    model = CrossEncoder(a.base_model, num_labels=1, max_length=a.max_length, device=device)
    evaluator = CrossEncoderRerankingEvaluator(val_samples, at_k=10, always_rerank_positives=False, name="re_ranker")
    print("before training:", {k: round(v, 4) for k, v in evaluator(model).items()})

    n_neg = sum(r["label"] == 0 for r in rows)
    n_pos = len(rows) - n_neg
    loss = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(n_neg / n_pos))   # balance 1 positive : 4 negatives

    args = CrossEncoderTrainingArguments(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        learning_rate=a.lr,
        warmup_steps=0.1,                     # float = fraction of total steps (Transformers v5)
        fp16=device == "cuda",
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_re_ranker_ndcg@10",
        logging_steps=25,
        seed=a.seed,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(model=model, args=args, train_dataset=train_ds, loss=loss, evaluator=evaluator)
    trainer.train()

    print("after training:", {k: round(v, 4) for k, v in evaluator(model).items()})
    model.save_pretrained(f"{a.out}/final")
    print(f"saved {a.out}/final")


if __name__ == "__main__":
    main()
