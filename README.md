# Alternatif Veriyle Kredi Risk Analizi

Banka geçmişi olmayan kişilerin kredi riskini, kredi skorları yerine **ödeme alışkanlıklarından** tahmin eden ve her kararının nedenini açıklayan uçtan uca bir sistem. Bitirme ve portföy projesi olarak geliştirildi.

> **Temel bulgu:** Kredi kurumlarında kaydı olmayan 8.776 kişilik test grubunda, ödeme alışkanlığı bilgisi ROC-AUC değerini **0,688'den 0,716'ya** çıkardı. Farkın %95 güven aralığı 0,017 ile 0,039 arasında, yani sıfırın üstünde.

## İçindekiler

- [Problem](#problem)
- [Sonuçlar](#sonuçlar)
- [Sistem nasıl çalışıyor?](#sistem-nasıl-çalışıyor)
- [Kurulum](#kurulum)
- [API](#api)
- [Sentetik veri uyarısı](#sentetik-veri-uyarısı)
- [Adillik ve hukuk](#adillik-ve-hukuk)
- [Sınırlılıklar](#sınırlılıklar)

## Problem

Bankalar karar verirken kredi skorlarına ve kredi kurumu kayıtlarına bakar. Bu kayıtlara sahip olmayan kişiler değerlendirilemez ve krediye erişemez. Bu proje şu soruyu soruyor: **Geleneksel kredi verisi olmadan ne kadar iyi tahmin yapılabilir?**

Veri olarak Kaggle'daki [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) yarışması kullanıldı. Bilgiler üç gruba ayrıldı:

| Grup | İçerik | Kullanım |
|---|---|---|
| **G1** | Başvuru formu: gelir, kredi tutarı, çalışma süresi | Ana model |
| **G2** | Ödeme alışkanlığı: gecikmeler, eksik ödemeler, kart kullanımı | Ana model |
| **G3** | Kredi kurumu kayıtları ve hazır kredi skorları | Yalnızca karşılaştırma |

G2'deki kayıtlar kredi taksitleridir. Fatura ödeme alışkanlığının yerine geçen bir gösterge olarak kullanıldı.

## Sonuçlar

### Hangi bilgi ne kadar işe yarıyor?

5 katlı çapraz doğrulama, CatBoost, 246.008 kişi (ROC-AUC):

| Bilgi grubu | Herkes | Kredi kurumu kaydı olmayanlar |
|---|---|---|
| G1 | 0,674 | 0,665 |
| **G1 + G2 (ana model)** | **0,702** | **0,704** |
| G1 + G2 + G3 | 0,764 | 0,747 |

Kaydı olmayan kişilerde ödeme alışkanlığı, kredi skorlarının da eklenmesiyle ulaşılan toplam iyileşmenin yaklaşık yarısını tek başına sağlıyor. Bu oran yalnızca geliştirme verisinde ölçüldü.

### Son test

Verinin %20'si baştan ayrıldı ve bütün kararlar verildikten sonra **bir kez** kullanıldı (61.503 kişi):

| | G1 | G1 + G2 |
|---|---|---|
| Herkes, ROC-AUC | 0,680 | **0,704** |
| Kaydı olmayanlar, ROC-AUC | 0,688 | **0,716** |

### Diğer bulgular

- **SMOTE işe yaramadı.** PR-AUC 0,184'ten 0,152'ye düştü. Sınıf ağırlığı sıralamayı iyileştirmedi, ama tahmin edilen ortalama riski %8'den %44'e şişirdi. Ana modelde ikisi de kullanılmadı.
- **Boosting, klasik yöntemi geçti.** CatBoost, WoE dönüşümlü lojistik regresyondan 0,013 ROC-AUC daha iyi.
- **Karar kuralı riski azaltıyor.** Herkeste %8,1 olan ödeme güçlüğü oranı, onaylanan grupta %5,9.

Bütün sayılar [`results/`](results/) klasöründeki dosyalardan gelir.

## Sistem nasıl çalışıyor?

```mermaid
flowchart LR
    K[Kurum] -->|JWT| D
    S[Streamlit demo] --> D[Django API]
    D -->|skor iste| F[FastAPI skorlama]
    F --> M[(Model A / B)]
    D <--> P[(PostgreSQL)]
    D -->|toplu iş| R[(Redis)]
    R --> C[Celery işçisi]
    C -->|skor iste| F
    C --> P
```

1. Django başvuruyu kaydeder ve kişinin ödeme özetini veritabanından bulur.
2. FastAPI riski ve riski en çok artıran üç bilgiyi (SHAP) hesaplar.
3. Django kararı verir ve **değiştirilemez** bir kayıt olarak saklar.

| Ödeme güçlüğü olasılığı | Karar |
|---|---|
| %12,5'in altı | Onay |
| %12,5 ile %25 arası | Manuel inceleme |
| %25 ve üstü | Ret |

Eşikler [`config/decision.yaml`](config/decision.yaml) içindeki marj ve kayıp varsayımlarından hesaplanır. Bunlar gerçek bir kurumun değerleri değildir.

**Teknolojiler:** Python 3.13, CatBoost, LightGBM, scikit-learn, optbinning, Optuna, MLflow, Fairlearn, sentence-transformers, Django REST Framework, FastAPI, Celery, Redis, PostgreSQL, Streamlit, Docker Compose.

| Klasör | İçerik |
|---|---|
| `packages/` | Eğitim ile servislerin paylaştığı özellik ve karar kodu |
| `ml/` | Veri hazırlama, deneyler, eğitim ve raporlar |
| `services/scoring/` | FastAPI skorlama servisi |
| `services/api/` | Django API, karar kayıtları ve toplu işler |
| `demo/` | Streamlit ekranı |
| `tests/` | Testler. Kaggle verisi veya eğitilmiş model gerektirmez. |

## Kurulum

Kaggle verisi ve eğitilmiş modeller depoda **yoktur**, çünkü veri paylaşılamaz. Sistemi çalıştırmadan önce modelleri kendi bilgisayarında eğitmen gerekir. Komutlar Windows PowerShell içindir ve proje klasöründe çalıştırılır.

**Gerekenler:** Python 3.13, Docker Desktop, Kaggle hesabı.

### 1. Paketleri kur

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r services/scoring/requirements.txt -r services/api/requirements.txt -r demo/requirements.txt
pip install pyarrow lightgbm optbinning imbalanced-learn optuna mlflow fairlearn sentence-transformers
pip install pytest pytest-mock pytest-django ruff
pip install -e packages/credit_features -e packages/credit_decision
```

### 2. Testleri çalıştır

```powershell
python -m pytest -q
```

### 3. Veriyi indir ve modelleri eğit

[Yarışma sayfasında](https://www.kaggle.com/c/home-credit-default-risk/data) kuralları kabul et, verinin tamamını indir ve CSV dosyalarını `data/raw/` klasörüne çıkar. Sonra sırayla:

```powershell
python -c "from pathlib import Path; from ml.ingest import convert_raw; convert_raw(Path('data/raw'), Path('data/parquet'))"
python -m ml.experiments.train_final_models
python -m ml.export_features
python -m ml.experiments.build_model_b
python -m ml.export_demo
```

| Komut | Ürettiği |
|---|---|
| `convert_raw` | Kontrol edilmiş Parquet tabloları |
| `train_final_models` | Ana model (Model A) ve karşılaştırma modeli |
| `export_features` | Kişilerin ödeme özetleri |
| `build_model_b` | Sentetik veri ve demo modeli (Model B). İlk seferde yaklaşık 470 MB'lık bir dil modeli indirir. |
| `export_demo` | Demo ekranındaki 20 kişi |

### 4. Sistemi aç

`.env.example` dosyasını `.env` adıyla kopyala ve `degistir` yazan üç değeri kendi rastgele değerlerinle değiştir:

```powershell
Copy-Item .env.example .env
```

Sonra bütün sistemi tek komutla başlat:

```powershell
docker compose up --build -d
```

Demo ekranı `http://localhost:8501`, API `http://localhost:8000` adresinde açılır. İlk açılışta ödeme özetleri veritabanına yüklendiği için birkaç dakika sürebilir. Kapatmak için `docker compose down` kullan, veriler silinmez.

## API

Bütün adresler JWT bileti ister. Kurumlar yalnızca kendi kayıtlarını görebilir.

| Adres | Görevi |
|---|---|
| `POST /api/v1/token/` | Kullanıcı adı ve şifreyle bilet al |
| `POST /api/v1/applications` | Başvuru gönder ve kararı al |
| `GET /api/v1/applications/{id}` | Başvuruyu ve kararını gör |
| `POST /api/v1/applications/{id}/score` | Beklemede kalan başvuruyu yeniden skorlat |
| `POST /api/v1/batches` | En fazla 500 başvuruyu arka planda skorlat |
| `GET /api/v1/batches/{id}` | Toplu işin durumunu gör |

Örnek istek:

```json
{
  "sk_id_curr": 100001,
  "model": "A",
  "application": {
    "AMT_INCOME_TOTAL": 150000,
    "AMT_CREDIT": 450000,
    "NAME_INCOME_TYPE": "Working"
  }
}
```

Cinsiyet ve yaş gibi alanlar gönderilirse istek 400 ile reddedilir. Skorlama servisi kapalıysa 503 döner ve başvuru beklemede kalır. Kararı verilmiş bir başvuru yeniden skorlanmak istenirse 409 döner.

## Sentetik veri uyarısı

Gerçek e-ticaret, fatura ve Türkçe yorum verisi bulunmadığı için bu veriler **yapay olarak üretildi**. Amaç, böyle bir verinin sisteme nasıl gireceğini göstermek.

- Ödeme güçlüğü sinyali bu verilere bilerek eklendi. Bu yüzden **Model B'nin başarısı hiçbir yerde raporlanmaz**.
- Model B'nin sonuçları demo ekranında sarı bir uyarıyla gösterilir.
- Sentetik veri Model A'ya ulaşamaz. Bu kural testlerle korunur.

Nedenini bir örnek gösteriyor: Aynı kişi, aynı formla Model A'dan %9,4 ile **onay**, Model B'den %52,7 ile **ret** aldı. Kararı, yapay fatura bilgisi değiştirdi.

## Adillik ve hukuk

Cinsiyet, yaş, medeni durum, çocuk sayısı ve aile büyüklüğü modele verilmez. Buna rağmen gruplar arasında fark kaldı:

| Grup | Gerçek ödeme güçlüğü | Onay oranı | Ödeyecek kişilerin ret oranı |
|---|---|---|---|
| Kadın | %7,0 | %85,4 | %1,3 |
| Erkek | %10,1 | %78,9 | %2,3 |
| 30 yaş altı | %11,5 | %72,4 | %3,0 |
| 30-50 yaş | %8,7 | %80,9 | %1,9 |
| 50 yaş ve üstü | %5,7 | %91,4 | %0,6 |

Farkın bir kısmı gerçek risk farkından geliyor. Ancak bir bilgiyi modelden çıkarmak etkisini tamamen silmiyor: Örneğin emeklilik bilgisi yaşı dolaylı olarak ele veriyor. Yaşanan bölgenin puanı da benzer bir risk taşıyor.


Bu proje eğitim amaçlıdır. Gerçek kredi kararlarında kullanılmaya uygun değildir.

## Sınırlılıklar

- Veride başvuru tarihi yok, bu yüzden model zamana göre ayrılmış bir testle sınanamadı.
- Yalnızca kredi verilmiş kişilerin sonucu biliniyor. Reddedilenlerin ödeyip ödemeyeceği bilinmiyor.
- Karar eşikleri varsayıma dayanıyor ve varsayımlar değişince ret oranı %0,3 ile %12,9 arasında oynuyor.
- Karar dağılımı ve adillik oranları geliştirme verisinden hesaplandı, hafif iyimser olabilir.
- Sentetik yorumlar az sayıda kalıptan üretildi. Dil modelinin gerçek metinlerdeki katkısı ölçülmedi.

Ayrıntılı tasarım kararları [tasarım belgesinde](docs/superpowers/specs/2026-11-10-alternatif-veri-kredi-risk-design.md) bulunuyor.
