import os

from django.contrib.auth.models import User
from django.core.management.base import BaseCommand, CommandError


def _required(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise CommandError(f"{name} ortam değişkeni tanımlı değil")
    return value


class Command(BaseCommand):
    help = "DEMO_USERNAME ve DEMO_PASSWORD ile yetkisiz demo hesabını oluşturur veya günceller."

    def handle(self, *args, **options):
        username = _required("DEMO_USERNAME")
        password = _required("DEMO_PASSWORD")

        user = User.objects.filter(username=username).first() or User(username=username)
        if user.is_staff or user.is_superuser:
            raise CommandError(f"'{username}' bir yönetici hesabı, demo hesabı olarak kullanılamaz")

        user.set_password(password)
        user.save()
        self.stdout.write(self.style.SUCCESS(f"Demo hesabı hazır: {username}"))
