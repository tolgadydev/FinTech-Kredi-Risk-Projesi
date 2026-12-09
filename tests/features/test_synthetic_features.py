import numpy as np
import pandas as pd
import pytest
from credit_features.synthetic import SYN_COLUMNS, build_synthetic


@pytest.fixture
def tables():
    orders = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2],
            "amount": [100.0, 300.0, 50.0],
            "returned": [True, False, False],
        }
    )
    invoices = pd.DataFrame(
        {
            "SK_ID_CURR": [1] * 12 + [2] * 12 + [3] * 12,
            "paid_late": [True] * 3 + [False] * 9 + [False] * 12 + [True] * 12,
        }
    )
    return orders, invoices


def test_order_summaries(tables):
    summary = build_synthetic(*tables)
    assert summary.loc[1, "syn_order_count"] == 2
    assert summary.loc[1, "syn_order_amount_mean"] == pytest.approx(200.0)
    assert summary.loc[1, "syn_return_share"] == pytest.approx(0.5)


def test_invoice_late_share(tables):
    summary = build_synthetic(*tables)
    assert summary.loc[1, "syn_invoice_late_share"] == pytest.approx(0.25)
    assert summary.loc[2, "syn_invoice_late_share"] == 0.0


def test_person_without_orders_is_kept(tables):
    summary = build_synthetic(*tables)
    assert summary.loc[3, "syn_invoice_late_share"] == 1.0
    assert np.isnan(summary.loc[3, "syn_order_count"])


def test_columns_are_exact_and_synthetic(tables):
    summary = build_synthetic(*tables)
    assert list(summary.columns) == SYN_COLUMNS
    assert all(column.startswith("syn_") for column in summary.columns)