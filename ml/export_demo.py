import json
from pathlib import Path

import pandas as pd
from credit_features.application import RAW_G1_COLUMNS

DEMO_SIZE = 20
SOURCE = Path("data/parquet/application_test.parquet")
OUTPUT = Path("data/demo/applicants.json")


def applicant_records(applications: pd.DataFrame, n: int) -> list[dict]:
    people = applications.head(n)
    forms = people[RAW_G1_COLUMNS].astype(object)
    forms = forms.where(forms.notna(), None).to_dict(orient="records")
    ids = people["SK_ID_CURR"].astype(int).tolist()
    return [
        {"sk_id_curr": sk_id_curr, "application": form}
        for sk_id_curr, form in zip(ids, forms, strict=True)
    ]


def main() -> None:
    records = applicant_records(pd.read_parquet(SOURCE), DEMO_SIZE)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(records)} demo kişisi yazıldı: {OUTPUT}")


if __name__ == "__main__":
    main()