import pandas as pd

SYN_COLUMNS = [
    "syn_order_count",
    "syn_order_amount_mean",
    "syn_return_share",
    "syn_invoice_late_share",
]


def build_synthetic(orders: pd.DataFrame, invoices: pd.DataFrame) -> pd.DataFrame:
    grouped = orders.groupby("SK_ID_CURR")
    order_summary = pd.DataFrame(
        {
            "syn_order_count": grouped.size().astype(float),
            "syn_order_amount_mean": grouped["amount"].mean(),
            "syn_return_share": grouped["returned"].mean(),
        }
    )
    late_share = invoices.groupby("SK_ID_CURR")["paid_late"].mean().rename("syn_invoice_late_share")
    return (
        order_summary.join(late_share, how="outer")
        .reindex(columns=SYN_COLUMNS)
        .rename_axis("SK_ID_CURR")
    )