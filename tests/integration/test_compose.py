import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
ML_LIBRARIES = {"pandas", "numpy", "scikit-learn", "catboost", "lightgbm", "shap", "torch"}


@pytest.fixture(scope="module")
def services():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]


def _packages(requirements: Path) -> set[str]:
    lines = requirements.read_text(encoding="utf-8").splitlines()
    return {line.split("==")[0].split("[")[0].strip().lower() for line in lines if line.strip()}


def test_all_services_are_defined(services):
    assert {"postgres", "redis", "scoring", "init", "api", "worker", "demo"} == set(services)


def test_only_api_and_demo_are_reachable_from_this_computer(services):
    published = {name: s["ports"] for name, s in services.items() if "ports" in s}
    assert set(published) == {"api", "demo"}
    assert all(port.startswith("127.0.0.1:") for ports in published.values() for port in ports)


def test_models_are_mounted_only_into_scoring_and_read_only(services):
    users = {
        name: [v for v in s.get("volumes", []) if v.startswith("./models")]
        for name, s in services.items()
    }
    assert {name for name, volumes in users.items() if volumes} == {"scoring"}
    assert all(volume.endswith(":ro") for volume in users["scoring"])


def test_api_image_has_no_ml_library():
    assert not _packages(ROOT / "services" / "api" / "requirements.txt") & ML_LIBRARIES


def test_every_setting_compose_requires_is_in_example():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    required = set(re.findall(r"\$\{(\w+):\?", compose))
    assert required
    assert not [name for name in required if f"{name}=" not in example]


def test_secrets_and_data_stay_out_of_images():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert {".env", "data", "models", ".venv", ".git"} <= set(ignored)
