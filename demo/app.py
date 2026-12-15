import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from api_client import ApiClient, DemoError
from presentation import band_label, clean_form, model_label, percent

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
ROOT = Path(__file__).resolve().parents[1]
APPLICANTS = Path(os.environ.get("DEMO_APPLICANTS", ROOT / "data" / "demo" / "applicants.json"))
EXAMPLE = {
    "sk_id_curr": 999999999,
    "application": {
        "AMT_INCOME_TOTAL": 150000.0,
        "AMT_CREDIT": 450000.0,
        "AMT_ANNUITY": 22000.0,
        "AMT_GOODS_PRICE": 400000.0,
        "DAYS_EMPLOYED": -1500.0,
        "REGION_RATING_CLIENT": 2.0,
        "NAME_CONTRACT_TYPE": "Cash loans",
        "NAME_INCOME_TYPE": "Working",
        "OCCUPATION_TYPE": "Laborers",
        "ORGANIZATION_TYPE": "School",
        "FLAG_OWN_CAR": "N",
        "FLAG_OWN_REALTY": "Y",
    },
}
NUMBERS = {
    "AMT_INCOME_TOTAL": "Toplam gelir",
    "AMT_CREDIT": "İstenen kredi tutarı",
    "AMT_ANNUITY": "Yıllık taksit tutarı",
    "AMT_GOODS_PRICE": "Alınacak ürünün fiyatı",
}
YES_NO = {"FLAG_OWN_CAR": "Arabası var", "FLAG_OWN_REALTY": "Evi var"}
BAND_BOXES = {"approve": st.success, "manual_review": st.warning, "reject": st.error}


def load_applicants() -> dict[int, dict]:
    people = [EXAMPLE]
    if APPLICANTS.exists():
        people = json.loads(APPLICANTS.read_text(encoding="utf-8"))
    return {person["sk_id_curr"]: person["application"] for person in people}


def credentials() -> tuple[str, str]:
    username = os.environ.get("DEMO_USERNAME", "")
    password = os.environ.get("DEMO_PASSWORD", "")
    if username and password:
        return username, password
    st.sidebar.header("Giriş")
    return (
        st.sidebar.text_input("Kullanıcı adı"),
        st.sidebar.text_input("Şifre", type="password"),
    )


def application_form(person: int, original: dict) -> tuple[dict, str, bool]:
    form = dict(original)
    with st.form(f"form_{person}"):
        left, right = st.columns(2)
        for i, (name, label) in enumerate(NUMBERS.items()):
            column = left if i % 2 == 0 else right
            form[name] = column.number_input(
                label, min_value=0.0, value=original.get(name), step=1000.0, key=f"{person}_{name}"
            )
        for column, (name, label) in zip((left, right), YES_NO.items(), strict=True):
            checked = column.checkbox(label, original.get(name) == "Y", key=f"{person}_{name}")
            form[name] = "Y" if checked else "N"
        model = st.radio(
            "Model",
            ["A", "B"],
            format_func={"A": "Model A (gerçek veri)", "B": "Model B (sentetik demo)"}.get,
            horizontal=True,
        )
        return clean_form(form), model, st.form_submit_button("Değerlendir", type="primary")


def show_decision(decision: dict) -> None:
    if decision["data_scope"] == "real":
        st.caption(model_label(decision["data_scope"]))
    else:
        st.warning(model_label(decision["data_scope"]))

    st.metric("Ödeme güçlüğü olasılığı", percent(decision["probability"]))
    BAND_BOXES.get(decision["band"], st.info)(f"Karar: {band_label(decision['band'])}")
    if decision["behaviour_missing"]:
        st.info("Bu kişinin ödeme geçmişi bulunamadı, karar yalnızca forma göre verildi.")

    st.subheader("Riski en çok yukarı iten bilgiler")
    if decision["band"] == "approve":
        st.caption("Toplam risk düşük. Aşağıdakiler yine de riski biraz artıran bilgiler.")
    for reason in decision["reasons"]:
        st.write(f"- {reason['text']}")
    chart = alt.Chart(pd.DataFrame(decision["reasons"])[["text", "contribution"]]).mark_bar()
    st.altair_chart(
        chart.encode(
            x=alt.X("contribution", title="Etki"),
            y=alt.Y("text", title=None, sort=None, axis=alt.Axis(labelLimit=400)),
        )
    )
    st.caption(f"Model sürümü: {decision['model_version']}")


st.set_page_config(page_title="Kredi Risk Demosu")
st.title("Kredi Risk Değerlendirmesi")

applicants = load_applicants()
username, password = credentials()
person = st.selectbox("Kişi", list(applicants), format_func=lambda number: f"Kişi {number}")
form, model, submitted = application_form(person, applicants[person])

if submitted:
    try:
        client = ApiClient(API_URL)
        client.login(username, password)
        with st.spinner("Değerlendiriliyor..."):
            result = client.submit(person, form, model)
    except DemoError as error:
        st.error(str(error))
    else:
        show_decision(result["decision"])