"""Train the AI Text Analyzer and write ``models/model.json`` (every statistic) and ``models/model.joblib`` (the trees).

    python scripts/train.py                       # uses the Kaggle CSV, the HC3 file and the llm-generated-texts file found under data/raw
    python scripts/train.py --no-hc3 --no-llmgen  # the Kaggle abstracts alone
    python scripts/train.py --data my.csv --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.preprocessing.dataset import DatasetError  # noqa: E402
from app.training.runner import boosted_model_path, find_dataset_csv, find_hc3_jsonl, find_llmgen_parquet, run_training  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="CSV file (default: first CSV under data/raw)")
    parser.add_argument("--out", type=Path, default=BACKEND_ROOT / "models" / "model.json")
    parser.add_argument("--seed", type=int, default=42, help="random seed for the 80/20 split")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument("--hc3", type=Path, help="HC3 all.jsonl (default: found under data/raw/hc3 if downloaded)")
    parser.add_argument("--no-hc3", action="store_true", help="train on the Kaggle CSV alone")
    parser.add_argument("--llmgen", type=Path, help="llm-generated-texts .parquet (default: found under data/raw/llmgen if downloaded)")
    parser.add_argument("--no-llmgen", action="store_true", help="leave out the llm-generated-texts essays, news and stories")
    parser.add_argument("--per-source-cap", type=int, default=2000, help="questions or prompts used per topic or kind of writing")
    parser.add_argument("--text-col")
    parser.add_argument("--label-col")
    args = parser.parse_args()

    data = args.data or find_dataset_csv(BACKEND_ROOT / "data" / "raw" / "datasets")
    hc3 = None if args.no_hc3 else (args.hc3 or find_hc3_jsonl(BACKEND_ROOT / "data" / "raw" / "hc3"))
    llmgen = None if args.no_llmgen else (args.llmgen or find_llmgen_parquet(BACKEND_ROOT / "data" / "raw" / "llmgen"))
    if data is None and hc3 is None and llmgen is None:
        print("No data found. Put the Kaggle CSV under backend/data/raw, HC3 under backend/data/raw/hc3 or the llm-generated-texts file under "
              "backend/data/raw/llmgen, or pass --data / --hc3 / --llmgen.", file=sys.stderr)
        return 2

    try:
        artifact = run_training(
            data, args.out, args.seed, args.test_size, args.min_words, args.text_col, args.label_col,
            hc3_path=hc3, per_source_cap=args.per_source_cap, llmgen_path=llmgen,
        )
    except DatasetError as exc:
        print(f"Dataset problem: {exc}", file=sys.stderr)
        return 2

    ev, s = artifact["evaluation"], artifact["split"]
    t, m = ev["text_level"], ev["length_matched"]
    print(f"Learned from {s['train_rows']} texts, tested on {s['test_rows']} unseen texts.")
    print(f"All test texts:         accuracy {t['confusion']['accuracy']:.3f}  AUC {t['auc']:.3f} "
          f"(95% CI {t['auc_ci_low']:.3f}-{t['auc_ci_high']:.3f})")
    print(f"Equal-length passages:  balanced accuracy {m['balanced_accuracy']:.3f}  AUC {m['auc']:.3f}  "
          f"(humans correct {m['specificity']:.3f}, AI caught {m['recall']:.3f}, {m['n']} passages of {m['band'][0]}-{m['band'][1]} words)")
    for name, r in ev["by_source"].items():
        auc_text = "n/a" if r["auc"] is None else f"{r['auc']:.3f}"
        print(f"  {name:22} n={r['n']:5}  accuracy {r['accuracy']:.3f}  AI caught {r['recall']:.3f}  humans cleared {r['specificity']:.3f}  AUC {auc_text}")
    if ev["unseen_source"]:
        print("Same test texts, scored by a model that never studied that kind of writing:")
        for name, r in ev["unseen_source"].items():
            auc_text = "n/a" if r["auc"] is None else f"{r['auc']:.3f}"
            print(f"  {name:22} n={r['n']:5}  accuracy {r['accuracy']:.3f}  balanced {r['balanced_accuracy']:.3f}  AUC {auc_text}")
    mc = artifact["model_comparison"]
    print(f"Cross-validated accuracy on whole texts ({mc['cv_folds']} folds): "
          + ", ".join(f"{label} {mc[key]['cv_accuracy']:.3f} (AUC {mc[key]['cv_auc']:.3f})"
                      for key, label in (("naive_bayes", "Naive Bayes"), ("qda", "full Gaussian"), ("boosted", "boosted trees"))))
    print(f"Everyday-word table: {len(artifact['word_evidence']['vocabulary'])} words common to every kind of writing.")
    print(f"Saved {args.out} and {boosted_model_path(args.out).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
