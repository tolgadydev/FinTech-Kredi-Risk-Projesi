from django.core.management.base import BaseCommand

from credit.loading import PREFIXES, load_behaviour
from credit.models import BehaviourFeatures


class Command(BaseCommand):
    help = "Ödeme geçmişi özetlerini bir JSONL dosyasından veritabanına yükler."

    def add_arguments(self, parser):
        parser.add_argument("path", help="JSONL dosyasının yolu")
        parser.add_argument("--scope", choices=list(PREFIXES), default="real")
        parser.add_argument(
            "--if-empty", action="store_true", help="Bu türde özet zaten varsa hiçbir şey yükleme"
        )

    def handle(self, *args, **options):
        scope = options["scope"]
        if options["if_empty"] and BehaviourFeatures.objects.filter(scope=scope).exists():
            self.stdout.write(f"'{scope}' özetleri zaten yüklü, atlandı")
            return
        count = load_behaviour(options["path"], scope)
        self.stdout.write(self.style.SUCCESS(f"{count} özet yüklendi ({scope})"))
