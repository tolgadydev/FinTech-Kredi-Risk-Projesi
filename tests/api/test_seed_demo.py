import pytest
from django.contrib.auth.models import User
from django.core.management import CommandError, call_command


@pytest.fixture
def demo_env(monkeypatch):
    monkeypatch.setenv("DEMO_USERNAME", "demo")
    monkeypatch.setenv("DEMO_PASSWORD", "ilk-demo-sifresi")


def test_creates_ordinary_user(db, demo_env):
    call_command("seed_demo")
    user = User.objects.get(username="demo")
    assert user.check_password("ilk-demo-sifresi")
    assert not user.is_staff and not user.is_superuser


def test_running_again_updates_password(db, demo_env, monkeypatch):
    call_command("seed_demo")
    monkeypatch.setenv("DEMO_PASSWORD", "yeni-demo-sifresi")
    call_command("seed_demo")
    assert User.objects.count() == 1
    assert User.objects.get(username="demo").check_password("yeni-demo-sifresi")


@pytest.mark.parametrize("name", ["DEMO_USERNAME", "DEMO_PASSWORD"])
def test_missing_setting_stops_command(db, demo_env, monkeypatch, name):
    monkeypatch.delenv(name)
    with pytest.raises(CommandError, match=name):
        call_command("seed_demo")
    assert User.objects.count() == 0


def test_admin_account_is_never_changed(db, demo_env):
    User.objects.create_superuser("demo", password="yonetici-sifresi")
    with pytest.raises(CommandError, match="yönetici"):
        call_command("seed_demo")
    assert User.objects.get(username="demo").check_password("yonetici-sifresi")
