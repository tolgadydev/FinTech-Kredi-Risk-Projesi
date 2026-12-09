import json
from pathlib import Path

import numpy as np
import pandas as pd
from credit_features.synthetic import build_synthetic

from ml.dataset import build_dataset
from ml.experiments.feature_comparison import DATA_DIR, load_dev_ids
from ml.export_features import write_jsonl
from ml.synthetic.generate import generate
from ml.synthetic.text import embed_reviews, minilm_encoder
from ml.tracking import log_bundle
from ml.train_final import train_bundle

SAMPLE_SIZE = 50_000
DEMO_SIZE = 20
SYNTHETIC_DIR = Path("data/synthetic")
FEATURES_OUT = Path("data/features/behaviour_synthetic.jsonl")
MODEL_DIR = Path("models/model_b")
BEST_PARAMS = Path("results/best_params.json")


def main() -> None:
    dev_ids = load_dev_ids()
    sample_ids = pd.Series(dev_ids).sample(n=SAMPLE_SIZE, random_state=42).to_numpy()
    demo_ids = (
        pd.read_parquet(DATA_DIR / "application_test.parquet", columns=["SK_ID_CURR"])
        ["SK_ID_CURR"]
        .head(DEMO_SIZE)
        .to_numpy()
    )

    X_all, y_all = build_dataset("G1G2", DATA_DIR)
    y = y_all.loc[sample_ids]

    print(f"Sentetik veri üretiliyor ({len(sample_ids)} + {len(demo_ids)} kişi)...", flush=True)
    tables = generate(np.concatenate([sample_ids, demo_ids]), target=y)
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(SYNTHETIC_DIR / f"{name}.parquet", index=False)

    print("Yorumlar MiniLM ile sayıya çevriliyor...", flush=True)
    text = embed_reviews(tables["reviews"], fit_ids=sample_ids, encoder=minilm_encoder())
    synthetic = build_synthetic(tables["orders"], tables["invoices"]).join(text)
    count = write_jsonl(synthetic, FEATURES_OUT)
    print(f"{count} kişinin sentetik özeti yazıldı: {FEATURES_OUT}", flush=True)

    best = json.loads(BEST_PARAMS.read_text(encoding="utf-8"))
    print("Model B eğitiliyor...", flush=True)
    path = train_bundle(
        X_all.loc[sample_ids].join(synthetic),
        y,
        MODEL_DIR,
        group="G1G2SYN",
        params=best["params"] or None,
        data_scope="synthetic_demo",
        model_name=best["model"],
        arm=best["arm"],
    )
    run_id = log_bundle(path, Path("mlruns"))
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    print(f"{meta['model_version']} kaydedildi, MLflow run {run_id}")
    print("Bu modelin puanları sentetik sinyal içerdiği için raporlanmaz.")


if __name__ == "__main__":
    main()