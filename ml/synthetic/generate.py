import numpy as np
import pandas as pd

CATEGORIES = ["Elektronik", "Giyim", "Market", "Kitap", "Ev ve Yaşam"]
CITIES = [
    "İstanbul", "Ankara", "İzmir", "Bursa", "Antalya",
    "Konya", "Gaziantep", "Kayseri", "Eskişehir", "Trabzon",
]
PRODUCTS = ["Telefon kılıfı", "Kulaklık", "Mont", "Kahve makinesi", "Roman", "Nevresim takımı"]
POSITIVE = [
    "{product} çok kaliteli, kargo hızlıydı.",
    "Siparişim {city} adresime zamanında ulaştı, teşekkürler.",
    "Fiyatına göre gayet başarılı bir ürün.",
    "Satıcı çok ilgiliydi, tekrar alışveriş yaparım.",
]
NEGATIVE = [
    "{product} bozuk geldi, iade etmek istiyorum.",
    "Kargo {city} şubesinde günlerce bekledi.",
    "Ürün açıklamadaki gibi değil, hiç memnun kalmadım.",
    "Ödemeyi yaptım ama sipariş iptal edildi, çok üzücü.",
]
BASE_RATES = {"late": 0.10, "returned": 0.08, "negative": 0.20}
RISK_BOOST = {"late": 0.25, "returned": 0.10, "negative": 0.25}


def _risk(ids: np.ndarray, target: pd.Series | None) -> np.ndarray:
    if target is None:
        return np.zeros(len(ids))
    return pd.Series(target).reindex(ids).fillna(0).to_numpy(dtype=float)


def _rate(name: str, risk: np.ndarray) -> np.ndarray:
    return BASE_RATES[name] + RISK_BOOST[name] * risk


def generate(ids, target: pd.Series | None, seed: int = 42) -> dict[str, pd.DataFrame]:
    ids = np.asarray(ids)
    rng = np.random.default_rng(seed)
    risk = _risk(ids, target)

    order_owner = np.repeat(np.arange(len(ids)), rng.poisson(6, len(ids)) + 1)
    orders = pd.DataFrame(
        {
            "SK_ID_CURR": ids[order_owner],
            "amount": np.round(rng.lognormal(mean=6.0, sigma=0.8, size=len(order_owner)), 2),
            "category": rng.choice(CATEGORIES, size=len(order_owner)),
            "returned": rng.random(len(order_owner)) < _rate("returned", risk[order_owner]),
        }
    )

    review_owner = np.repeat(np.arange(len(ids)), rng.integers(1, 4, len(ids)))
    negative = rng.random(len(review_owner)) < _rate("negative", risk[review_owner])
    template = rng.integers(0, len(POSITIVE), len(review_owner))
    product = rng.choice(PRODUCTS, len(review_owner))
    city = rng.choice(CITIES, len(review_owner))
    texts = [
        (NEGATIVE if is_negative else POSITIVE)[index].format(product=p, city=c)
        for is_negative, index, p, c in zip(negative, template, product, city, strict=True)
    ]
    reviews = pd.DataFrame({"SK_ID_CURR": ids[review_owner], "text": texts})

    invoice_owner = np.repeat(np.arange(len(ids)), 12)
    invoices = pd.DataFrame(
        {
            "SK_ID_CURR": ids[invoice_owner],
            "month": np.tile(np.arange(1, 13), len(ids)),
            "paid_late": rng.random(len(invoice_owner)) < _rate("late", risk[invoice_owner]),
        }
    )
    return {"orders": orders, "reviews": reviews, "invoices": invoices}