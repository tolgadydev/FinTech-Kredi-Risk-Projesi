import zlib

import numpy as np
import pandas as pd
import pytest

from ml.synthetic.generate import generate
from ml.synthetic.text import embed_reviews

IDS = np.arange(1, 61)


def fake_encoder(texts: list[str]) -> np.ndarray:
    return np.array([np.random.default_rng(zlib.crc32(t.encode())).normal(size=16) for t in texts])


@pytest.fixture
def reviews():
    return generate(IDS, None)["reviews"]


def test_one_row_per_person_with_synthetic_columns(reviews):
    out = embed_reviews(reviews, fit_ids=IDS[:40], encoder=fake_encoder, n_components=4)
    assert out.shape == (60, 4)
    assert list(out.columns) == [f"syn_text_pc_{i}" for i in range(4)]


def test_each_unique_sentence_is_encoded_once(reviews):
    seen = []

    def counting_encoder(texts):
        seen.extend(texts)
        return fake_encoder(texts)

    embed_reviews(reviews, fit_ids=IDS, encoder=counting_encoder, n_components=4)
    assert len(seen) == reviews["text"].nunique()


def test_other_people_do_not_change_what_pca_learns(reviews):
    fit_ids = IDS[:40]
    only_fit = embed_reviews(
        reviews[reviews["SK_ID_CURR"].isin(fit_ids)], fit_ids=fit_ids, encoder=fake_encoder, n_components=4
    )
    everyone = embed_reviews(reviews, fit_ids=fit_ids, encoder=fake_encoder, n_components=4)
    pd.testing.assert_frame_equal(everyone.loc[fit_ids], only_fit.loc[fit_ids])


def test_is_reproducible(reviews):
    first = embed_reviews(reviews, fit_ids=IDS, encoder=fake_encoder, n_components=4)
    second = embed_reviews(reviews, fit_ids=IDS, encoder=fake_encoder, n_components=4)
    pd.testing.assert_frame_equal(first, second)