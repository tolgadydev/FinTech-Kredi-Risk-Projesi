BANDS = {"approve": "Onay", "manual_review": "Manuel inceleme", "reject": "Ret"}
REAL_LABEL = "Gerçek veriyle eğitilmiş model"
DEMO_LABEL = "Demo modeli: sentetik veri içerir, sonucu gerçek bir değerlendirme değildir"


def band_label(band: str) -> str:
    return BANDS.get(band, band)


def model_label(data_scope: str) -> str:
    return REAL_LABEL if data_scope == "real" else DEMO_LABEL


def percent(value: float) -> str:
    return f"%{value * 100:.1f}".replace(".", ",")


def clean_form(form: dict) -> dict:
    return {name: value for name, value in form.items() if value is not None and value != ""}