from credit_features.application import RAW_G1_COLUMNS

from ml.export_demo import applicant_records


def test_first_n_people_with_only_form_fields(app_df):
    records = applicant_records(app_df, n=2)
    assert [r["sk_id_curr"] for r in records] == [1, 2]
    assert set(records[0]["application"]) == set(RAW_G1_COLUMNS)


def test_missing_values_become_none(app_df):
    records = applicant_records(app_df, n=4)
    assert records[1]["application"]["OCCUPATION_TYPE"] is None
    assert records[3]["application"]["AMT_ANNUITY"] is None