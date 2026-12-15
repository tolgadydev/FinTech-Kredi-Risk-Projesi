import pytest

from demo.presentation import band_label, clean_form, model_label, percent


def test_synthetic_model_is_clearly_labelled():
    assert "sentetik" in model_label("synthetic_demo").lower()
    assert "sentetik" not in model_label("real").lower()


def test_unknown_model_is_never_presented_as_real():
    assert model_label("bilinmeyen") != model_label("real")


@pytest.mark.parametrize(
    "band, label",
    [("approve", "Onay"), ("manual_review", "Manuel inceleme"), ("reject", "Ret")],
)
def test_band_labels(band, label):
    assert band_label(band) == label


def test_percent_uses_turkish_format():
    assert percent(0.24202) == "%24,2"


def test_empty_form_fields_are_not_sent():
    form = {"AMT_CREDIT": 0.0, "OCCUPATION_TYPE": "", "AMT_ANNUITY": None}
    assert clean_form(form) == {"AMT_CREDIT": 0.0}