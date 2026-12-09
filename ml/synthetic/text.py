from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
Encoder = Callable[[list[str]], np.ndarray]


def minilm_encoder(model_name: str = MODEL_NAME) -> Encoder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, batch_size=64, show_progress_bar=True)


def embed_reviews(
    reviews: pd.DataFrame,
    fit_ids,
    encoder: Encoder,
    n_components: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    unique_texts = list(reviews["text"].unique())
    vectors = np.asarray(encoder(unique_texts))
    position = {text: i for i, text in enumerate(unique_texts)}
    rows = vectors[reviews["text"].map(position).to_numpy()]

    per_person = pd.DataFrame(rows, index=reviews["SK_ID_CURR"].to_numpy()).groupby(level=0).mean()
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(per_person[per_person.index.isin(fit_ids)])

    columns = [f"syn_text_pc_{i}" for i in range(n_components)]
    out = pd.DataFrame(pca.transform(per_person), index=per_person.index, columns=columns)
    return out.rename_axis("SK_ID_CURR")