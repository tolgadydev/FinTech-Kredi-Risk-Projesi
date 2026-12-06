# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Çalışma şekli

Bu bir bitirme/portföy projesi ve kodu kullanıcı kendisi yazıyor. Claude, sorulduğunda açıklar ve yönlendirir, istenmeden projeyi kodlamaya devam etmez. Açıklamalar sade Türkçeyle ve önce "neden" anlatılarak yapılır. Her adım TDD ile ilerler: önce test yazılır, başarısız olduğu görülür, sonra kod yazılır.

Kaynaklar, öncelik sırasıyla:

- `docs/superpowers/specs/2026-11-10-alternatif-veri-kredi-risk-design.md`: Bağlayıcı tasarım.
- `docs/superpowers/plans/2026-11-10-alternatif-veri-kredi-risk.md`: Görev bazında plan. Aşama 4'ten sonra kod plandan birçok noktada ayrıldı, aşağıdaki "Plandan bilinen farklar" bölümü önceliklidir.
- `YOL_HARITASI.md`: Kullanıcının izlediği aşamalar. "Aşama N" ile plandaki "Görev N" aynı numara değildir.

Aşama 0-11 tamamlandı. Sırada Aşama 12 (sentetik veri ve Model B), sonra 13 (Streamlit demo, Docker Compose, CI) ve 14 (rapor) var. Çalışmalar doğrudan `main` dalında yapılır.

## Komutlar

Windows PowerShell, proje kökünde, `.venv` etkin (`.\.venv\Scripts\Activate.ps1`). Python 3.13.

```powershell
pip install -e packages/credit_features
pip install -e packages/credit_decision
python -m pytest -q                                    # tüm testler, yaklaşık 5-6 dakika
python -m pytest tests/api/test_services.py -q         # tek dosya
python -m pytest tests/api/test_services.py::test_already_decided_application_is_not_scored_again -q
python -m ruff check .
```

Veri ve model hattı (sırasıyla; `data/` ve `models/` git'e girmez):

```powershell
python -c "from pathlib import Path; from ml.ingest import convert_raw; print(convert_raw(Path('data/raw'), Path('data/parquet')))"
python -m ml.experiments.feature_comparison --sample-frac 0.05   # --sample-frac ile hızlı deneme, sonuç *_sample.json'a yazılır
python -m ml.experiments.imbalance_comparison
python -m ml.experiments.tune_catboost --search-frac 0.1 --n-trials 15
python -m ml.experiments.train_final_models                      # models/model_a ve models/compare_g1
python -m ml.experiments.log_models                              # MLflow kaydı
python -m ml.experiments.decision_analysis                       # karar oranları, adillik, PSI
python -m ml.export_features                                     # data/features/behaviour_real.jsonl
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

`ml.experiments.run_final_exam` zaten çalıştırıldı ve `results/holdout_used.json` mührünü yazdı. Bir daha çalıştırılmaz.

Servisleri yerelde çalıştırmak (her biri ayrı terminalde):

```powershell
uvicorn app.main:app --app-dir services/scoring --port 8001      # FastAPI, Django bu portu bekler
python services/api/manage.py runserver                          # Django, port 8000
docker run --rm -d -p 6379:6379 --name kredi-redis redis:7       # Celery kuyruğu
celery --workdir services/api -A core worker --pool=solo --loglevel=info   # Windows'ta --pool=solo zorunlu
python services/api/manage.py migrate
python services/api/manage.py load_features data/features/behaviour_real.jsonl --scope real
```

## Mimari

```text
Kurum → Django (services/api, :8000) → FastAPI (services/scoring, :8001) → model paketi (models/model_a)
            ↓                    ↑
        SQLite/PostgreSQL    BehaviourFeatures (G2 özetleri, önceden yüklenir)
            ↓
        Redis → Celery işçisi (toplu skorlama)
```

**Paylaşılan paketler (`packages/`)**

- `credit_features`: Eğitim ve skorlamanın ortak kodu. `application.build_g1` (başvuru), `behaviour.build_g2` (ödeme alışkanlığı), `bureau.build_g3` (yalnızca kıyas), `frame.FeatureSpec`/`fit_spec`/`align_frame` (kolon düzeni ve görülmemiş kategoriler → `MISSING`), `bundle.Bundle`/`load_bundle` (model paketi okuma). `ml.train_final` bu ikisini yeniden dışa aktarır. Eğitim ile servisin aynı özellikleri üretmesi bu paketle sağlanır ve `tests/scoring/test_features.py` bunu test eder.
- `credit_decision`: Yalnızca PyYAML'a bağımlı karar kuralı. `config/decision.yaml` içindeki marj ve LGD'den `T_ret = m/(m+LGD)`, `T_onay = T_ret/2` hesaplanır. Django bunu kullanır.

**`ml/`**: Çevrimdışı hat. `dataset.build_features(group, data_dir, source)` / `build_dataset` G1, G1G2, G1G2G3 tablolarını kurar; `cv.cross_val_oof` OOF tahmin üretir; `models.make_model(name, arm, spec, params)` CatBoost/LightGBM ve `none`/`class_weight`/`smotenc` kollarını kurar; `train_final.train_bundle` OOF ile isotonic kalibratör öğrenip modeli tüm geliştirme verisiyle eğitir ve `model.joblib`, `calibrator.joblib`, `features.json`, `metadata.json` yazar. `experiments/` bu parçaları çağıran scriptlerdir; ortak test ayrımı `experiments/feature_comparison.load_dev_ids` ile `data/splits/holdout.parquet` dosyasından okunur.

**`services/scoring` (FastAPI)**: `app.main.create_app(model_dirs, reason_file)`. Paketler `lifespan` içinde yüklenir (`MODEL_A_DIR`, `MODEL_B_DIR`, `REASON_CODES` ortam değişkenleri); yüklenemeyen veya `features.json` ile uyuşmayan model servisi çökertmez, `/health` ve `/score` 503 döner. `ScoreRequest` `extra="forbid"` ile demografik alanları reddeder, `behaviour` yalnızca `g2_`/`syn_` önekli alanları kabul eder. Nedenler CatBoost'un yerleşik SHAP değerleriyle (`get_feature_importance(type="ShapValues")`) hesaplanır ve `config/reason_codes.yaml` ile Türkçeleştirilir.

**`services/api` (Django + DRF, proje adı `core`, uygulama `credit`)**:

- `models.py`: `Decision` değiştirilemez (`save`/`delete` ve `DecisionQuerySet.update/delete` `ImmutableRecordError` fırlatır, `Application` silinmesi `PROTECT` ile engellenir). `BehaviourFeatures` `(sk_id_curr, scope)` için tekildir.
- `services.score_application`: Karar varsa `AlreadyDecided`; `SCOPES_BY_MODEL` ile Model A yalnızca `real`, Model B `real`+`synthetic` özet alır; FastAPI çağrısı başarılıysa başvuru kilitlenip karar yazılır. `score_batch` servis kapanınca kalan kalemleri denemeden `partial` biter.
- `scoring_client`: httpx ile FastAPI çağrısı; bağlantı, durum kodu ve bozuk cevap hatalarının hepsi `ScoringUnavailable` olur.
- Adresler (`credit/urls.py`, JWT zorunlu): `POST/GET /api/v1/applications[/<id>]`, `POST /api/v1/applications/<id>/score`, `POST/GET /api/v1/batches[/<id>]`, `POST /api/v1/token/`. Kurumlar yalnızca kendi kayıtlarını görür (başkasınınkine 404). Biçim hatası 400, skorlama kapalı 503, karar zaten var 409, toplu iş 202.
- `loading.load_behaviour` JSONL'u 5.000'lik `bulk_create(update_conflicts=True)` ile tek işlemde yükler ve önek/tür uyuşmazlığını reddeder. `tasks.py` Celery görevleri; toplu iş `transaction.on_commit` ile kuyruğa konur, Redis kapalıysa iş `queued` kalır.

**Testler**: `--import-mode=importlib` ve `pythonpath` sayesinde `ml`, `app` (scoring) ve `core`/`credit` (api) doğrudan içe aktarılır. Testler gerçek veri veya model gerektirmez; küçük sahte tablolar ve `train_bundle(..., params={"iterations": 30})` ile eğitilen sahte paketler kullanılır. Sınır/sözleşme testleri `tests/integration/test_contract.py` içinde: Django'nun istek biçimi ve form alanları FastAPI şemasıyla aynı olmalı.

## Değişmez kurallar

- Model A yalnızca G1 ve G2 kullanır. G3 (`bureau`, `bureau_balance`, `EXT_SOURCE_*`) yalnızca kıyas içindir.
- Sentetik kolonlar `syn_` önekiyle başlar, yalnızca Model B'ye girer ve Model A'ya hiçbir yoldan ulaşmamalıdır. Model B (`data_scope=synthetic_demo`) için metrik raporlanmaz; `final_eval` ve `tracking.log_bundle` bunu zorlar.
- `CODE_GENDER`, `DAYS_BIRTH`, `NAME_FAMILY_STATUS`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS` özellik olamaz. Cinsiyet ve yaş grubu yalnızca adillik ölçümünde kullanılır.
- `DAYS_EMPLOYED = 365243` eksik değerdir. Sıfır paydalı oranlar sonsuz değil eksik değer olur.
- %20'lik test seti kullanıldı ve mühürlendi. Model, özellikler, eşikler veya kalibrasyon sınav sonucuna göre değiştirilmez. Sonraki analizler geliştirme verisindeki OOF tahminleriyle yapılır.
- SMOTE ve doldurma adımları yalnızca eğitim katlarında öğrenilir. Rastgelelik `seed = 42` ile sabitlenir.
- Django servisine ML kütüphanesi (pandas, numpy, catboost, sklearn) eklenmez. FastAPI dışarıya port açmaz.
- Kaggle verisi ve ondan türetilenler (`data/`, `results/kaggle_submission.csv`) depoya eklenmez; not defteri çıktılarında ham satır bulunmaz.

## Plandan bilinen farklar

- Python 3.12 yerine 3.13. Plandaki `Co-Authored-By` satırı kullanıcının commit'leri için geçerli değildir.
- `make_holdout` dosya yazmaz, yalnızca kimlik döndürür. `build_dataset` `FeatureSpec` döndürmez; spec yalnızca geliştirme verisinden çıkarılır.
- Ayar araması geliştirme verisinin %10'unda yapıldı, tüm veride varsayılanları geçemedi; `results/best_params.json` içinde `params: {}` ve kazanan `catboost/none`.
- Evidently pandas 3 ile uyumsuz olduğu için veri kayması `ml/drift.py` içindeki PSI ile ölçülür. SHAP paketi yerine CatBoost'un yerleşik SHAP değerleri kullanılır.
- `Bundle`/`load_bundle` `credit_features.bundle` içindedir. API cevabında karar `decision` alt nesnesidir; DRF biçim hatalarında 422 değil 400 döner. Toplu iş için `GET /api/v1/batches/<id>` eklendi.
- Yerelde FastAPI 8001 portunda çalışır (`SCORING_URL`). Django ayarları `DATABASE_URL`, `CELERY_BROKER_URL`, `DECISION_CONFIG`, `DJANGO_SECRET_KEY` ortam değişkenlerinden okunur; yoksa SQLite ve yerel varsayılanlar kullanılır. JWT imzası için `DJANGO_SECRET_KEY` en az 32 karakter olmalı.

## Bilinen tuzaklar

- Pandera `pandera.pandas` üzerinden içe aktarılır; tür dönüştürme hatası `SchemaErrors` fırlatabilir. `HomeCredit_columns_description.csv` `encoding="latin-1"` ile okunur.
- Testlerde sahte skorlama `monkeypatch.setattr(scoring_client, "score", ...)` ile yapılır; bu yüzden `services.py` fonksiyonu `scoring_client.score` olarak modül üzerinden çağırır. Aynı nedenle `views.py` Celery görevini `tasks.score_batch_task.delay` ile çağırır. `on_commit` testlerde ancak `django_capture_on_commit_callbacks(execute=True)` ile çalışır.
- Pylance DRF, Django test istemcisi, Celery görevleri ve pandas etiketleri için yanlış uyarılar verir. Çözüm dosya/satır bazında `# pyright: ...` yorumu veya `cast`; `pyproject.toml` içindeki `[tool.pyright] extraPaths` `app` ve `credit` paketlerinin bulunması için gereklidir.
- Windows PowerShell 5.1 `Invoke-RestMethod` Türkçe JSON'u bozar; cevabı `Invoke-WebRequest` ile alıp `[System.Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray())` ile çözümle.
- Optbinning `Pandas4Warning`, MLflow `SADeprecationWarning` ve Starlette `httpx2` uyarıları zararsızdır.
- Kalibrasyon basamaklı olduğu için farklı kişiler birebir aynı olasılığı alabilir; sıralama metrikleri ham tahminle hesaplanır.
