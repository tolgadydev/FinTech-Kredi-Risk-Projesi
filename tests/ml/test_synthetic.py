import numpy as np
import pandas as pd
import pytest

from ml.synthetic.generate import CATEGORIES, generate

IDS = np.arange(1, 201)


@pytest.fixture
def target():
    return pd.Series(np.r_[np.ones(100), np.zeros(100)].astype(int), index=IDS)


def test_same_seed_gives_same_data():
    first = generate(IDS, None, seed=42)
    second = generate(IDS, None, seed=42)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_different_seed_gives_different_data():
    first = generate(IDS, None, seed=42)["orders"]
    second = generate(IDS, None, seed=7)["orders"]
    assert not first.equals(second)


def test_tables_and_columns():
    tables = generate(IDS, None)
    assert set(tables) == {"orders", "reviews", "invoices"}
    assert {"SK_ID_CURR", "amount", "category", "returned"} <= set(tables["orders"].columns)
    assert set(tables["orders"]["category"]) <= set(CATEGORIES)
    assert {"SK_ID_CURR", "text"} <= set(tables["reviews"].columns)
    assert {"SK_ID_CURR", "month", "paid_late"} <= set(tables["invoices"].columns)
    assert len(tables["invoices"]) == 12 * len(IDS)


def test_every_person_has_orders_and_reviews():
    tables = generate(IDS, None)
    assert set(tables["orders"]["SK_ID_CURR"]) == set(IDS)
    assert set(tables["reviews"]["SK_ID_CURR"]) == set(IDS)


def test_reviews_are_turkish():
    text = " ".join(generate(IDS, None)["reviews"]["text"])
    assert any(letter in text for letter in "çğıöşü")


def test_target_adds_signal_to_late_invoices(target):
    invoices = generate(IDS, target)["invoices"]
    late = invoices.groupby("SK_ID_CURR")["paid_late"].mean()
    defaulters = late.loc[target[target == 1].index].mean()
    payers = late.loc[target[target == 0].index].mean()
    assert defaulters > payers + 0.1


def test_without_target_no_group_is_singled_out():
    invoices = generate(IDS, None)["invoices"]
    late = invoices.groupby("SK_ID_CURR")["paid_late"].mean()
    assert abs(late.loc[IDS[:100]].mean() - late.loc[IDS[100:]].mean()) < 0.1