تقرير توقع انسحاب العملاء (Customer Churn) — ثمانية

الخط المستخدم في التقرير: IBM Plex Sans Arabic (OTF)
مسار الخط داخل المشروع: assets/fonts/IBM-Plex-Sans-Arabic/
(أرفقت الخط داخل المشروع لضمان تطابق مخرجات التقرير محليًا وداخل Docker، خصوصًا عند تحويله إلى PDF.)

1) نظرة عامة
الهدف

بناء نموذج يتوقع المستخدمين الأكثر احتمالًا لإلغاء الاشتراك في منصة بث موسيقى تعمل بنظام الاشتراكات، اعتمادًا على سجلات الأحداث (Event Logs). الهدف العملي هو تمكين فرق الـRetention من استهداف شريحة صغيرة من المستخدمين “الأعلى مخاطرة” بإجراءات مناسبة.

ملخص تنفيذي

البيانات عبارة عن سجلات أحداث (Events) لكل مستخدم، مع عمود وقت ts وعمود نوع الحدث page.

تم تعريف الانسحاب (Churn) باستخدام حدث صريح ونهائي داخل السجلات: Cancellation Confirmation.

لتجنب تسرب البيانات، تم اعتماد نهج زمني: Cutoff لكل مستخدم + ميزات من نافذة 30 يومًا قبل الـCutoff + Label لأفق 14 يومًا بعده.

كنقطة انطلاق، تم تدريب Logistic Regression مع موازنة الفئات وتقييمه بمقاييس مناسبة لعدم توازن الفئات (PR-AUC وRecall@K).

تم دمج MLflow لتتبع التجارب وتسجيل المعلمات والنتائج وحفظ النماذج (Tracking).

تم تقديم النموذج عبر FastAPI وتغليف التشغيل بـ Docker لتوحيد البيئة.

2) فهم البيانات وتعريف الانسحاب (Churn Definition)
2.1 بنية البيانات (Schema)

البيانات على شكل JSON event logs. أهم الأعمدة المستخدمة:

userId: معرف المستخدم

ts: وقت الحدث (BIGINT) وتم التعامل معه كوقت بالميلي ثانية وتحويله إلى Timestamp

page: نوع الحدث/الصفحة (مثل: NextSong, Login, Logout, ...)

النسخة المصغرة (mini) تحتوي:

286,500 حدثًا

18 عمودًا
تم حفظ schema وعينة بيانات في: reports/schema_mini.json.

2.2 تعريف الانسحاب

اخترت تعريف churn بناءً على حدث صريح ونهائي داخل السجلات:

المستخدم يُعتبر منسحبًا إذا ظهر لديه الحدث Cancellation Confirmation.

يوجد أيضًا أحداث “نية/إشارة” قد تسبق الانسحاب:

Cancel, Downgrade, Submit Downgrade
هذه الأحداث لا تُستخدم كـLabel، لكنها تُستخدم كميزات قوية بشرط أن تكون قبل لحظة التنبؤ (cutoff) لتجنب التسرب.

3) إعداد البيانات ومنع تسرب البيانات (Leakage)
3.1 لماذا التسرب خطر هنا؟

لأن البيانات على شكل timeline؛ أي ميزات تُحسب من أحداث حصلت بعد لحظة التنبؤ ستعطي النموذج “معلومة مستقبلية” وترفع الأداء بشكل مضلل. لذلك التصميم الزمني هو جزء أساسي من الحل.

3.2 استراتيجية القطع الزمني (Cutoff) والنوافذ

اعتمدت التصميم التالي:

Lookback Window = 30 يومًا: بناء الميزات من آخر 30 يوم قبل cutoff.

Prediction Horizon = 14 يومًا: التنبؤ هل سيؤكد الإلغاء خلال 14 يومًا بعد cutoff.

تحديد cutoff_time لكل مستخدم:

إذا لدى المستخدم Cancellation Confirmation:

cutoff_time = churn_confirm_time - 14 days

إذا لم يملك:

cutoff_time = last_event_time - 14 days

تحديد Label:

label_churn_14d = 1 إذا حدث Cancellation Confirmation خلال (cutoff_time, cutoff_time + 14 days]

خلاف ذلك 0

بهذه الطريقة، كل الميزات تُحسب من الماضي فقط، والـLabel من المستقبل ضمن الأفق المحدد.

3.3 بناء datasets (Artifacts)

تم بناء datasets على مستوى المستخدم وحفظها بصيغة parquet:

mini v1 (counts فقط — للتأكد من صحة المنهج):

data/processed/dataset_mini_v1.parquet

users = 196

churn positives = 37 (~18.9%)

mini v2 (ميزات أقوى):

data/processed/dataset_mini_v2.parquet

full v2 (للتدريب الأقرب للواقع):

data/processed/dataset_full_v2.parquet

users = 383

churn positives = 67 (~17.5%)

3.4 سجل القرارات (Decision Log)

تعريف churn: اخترت Cancellation Confirmation لأنه حدث نهائي وصريح ويقلل الغموض مقارنةً بتعريفات inactivity.

منع التسرب: الميزات قبل cutoff_time فقط، والـLabel ضمن horizon بعده.

Lookback=30 يوم: لالتقاط سلوك حديث بدلًا من تاريخ بعيد.

Horizon=14 يوم: أفق عملي لإجراءات retention.

مقاييس التقييم: PR-AUC وRecall@K لأنها مناسبة عند عدم توازن الفئات واستهداف top-K.

Baseline model: Logistic Regression كنقطة انطلاق واضحة وقابلة للتفسير.

4) النمذجة والتقييم
4.1 النموذج الأساسي (Baseline)

بدأت بنموذج Logistic Regression لأنه:

سريع وسهل التفسير (baseline واضح)

يساعد على التأكد أن الـpipeline صحيح قبل الانتقال لنماذج أعقد

مناسب كبداية لبيانات tabular

تم استخدام:

Median Imputation لمعالجة القيم المفقودة (ظهرت في avg_song_len_30d لبعض المستخدمين بدون NextSong ضمن النافذة)

StandardScaler

class_weight="balanced"

5-Fold Stratified CV

4.2 المقاييس المستخدمة ولماذا

مع عدم توازن الفئات، الاعتماد على Accuracy غير مفيد. ركزت على:

PR-AUC (Average Precision) كمقياس أساسي

ROC-AUC كمؤشر إضافي

Precision/Recall/F1

Recall@K لأن السيناريو الواقعي غالبًا يستهدف أعلى شريحة مخاطرة (مثل top 10% أو top 20%).

4.3 نتائج وتحسن الميزات (mini)

v1 (counts فقط) على mini:

ROC-AUC ≈ 0.584

PR-AUC ≈ 0.322

F1 ≈ 0.274

Recall@20% ≈ 0.243

v2 (تنوع + نسب + “recent intent” + Imputer) على mini:

ROC-AUC ≈ 0.665

PR-AUC ≈ 0.342

F1 ≈ 0.389

Recall@20% ≈ 0.379

التحسن يشير إلى أن ميزات السلوك (نسب/تنوع/إشارات قريبة من cutoff) أكثر فائدة من العدّ الخام للأحداث.

4.4 نتائج baseline على full (الأقرب للواقع)

على dataset_full_v2.parquet:

ROC-AUC ≈ 0.598

PR-AUC ≈ 0.277

F1 ≈ 0.329

Recall@20% ≈ 0.301

Recall@10% ≈ 0.135

ملاحظة: عند تشغيل retrain لاحقًا، قد تختلف الأرقام قليلًا بسبب اختلاف الـCV splits أو تحديثات في البيانات؛ لذلك الاعتماد الرئيسي يكون على الاتجاه العام + ثبات المنهج.

4.5 تحليل أخطاء مبسّط (Error Analysis)

تم إجراء تحليل أخطاء على نسخة mini لمعرفة طبيعة FP/FN. لوحظ أن false positives كانت كثيرة نسبيًا، وهذا متوقع لأن:

التنبؤ ضمن أفق 14 يوم قد يصنف مستخدمين “مخاطرين” لكن لا ينسحبون ضمن الأفق بالضبط.

بعض الميزات تعكس “ضيق/انزعاج” مثل الإعلانات أو تغيّر السلوك، لكنها لا تعني إلغاء مؤكد خلال 14 يوم.

4.6 تجربة نموذج غير خطي

تمت تجربة CatBoostClassifier كنموذج غير خطي على full v2، لكن لم يتفوق على baseline (انخفضت PR-AUC وF1). لذلك تم اعتماد Logistic Regression كنقطة انطلاق مستقرة، مع قابلية العودة لنماذج غير خطية بعد تحسين الميزات أو إجراء tuning منهجي.

4.7 ضبط عتبة القرار (Threshold Tuning)

تم اختبار عدة thresholds باستخدام احتمالات Out-of-Fold لتجنب التحيز.

أفضل عتبة حسب F1 كانت 0.50:

Precision ≈ 0.246

Recall ≈ 0.493

F1 ≈ 0.328

كما أن خفض العتبة يرفع الاستدعاء بشكل كبير:

threshold 0.40 يعطي Recall ≈ 0.746 لكنه سيصنف نسبة أكبر كـhigh-risk.

تم حفظ sweep كامل في: reports/threshold_sweep_full.csv.

5) إعادة التدريب الدوري (Retraining)
5.1 لماذا نحتاج إعادة تدريب؟

في منتجات الاشتراكات يتغير سلوك المستخدمين مع الوقت (المواسم، حملات تسويق، تغيّر المحتوى، تغيّر تجربة المنتج). لذلك نحتاج تحديث دوري للميزات/النموذج.

5.2 ما الذي بُني داخل المشروع؟

تم بناء Pipeline مبسّط لإعادة التدريب الدوري يشمل:

إعادة بناء Dataset (full v2)

تدريب baseline وتسجيل النتائج في MLflow

تصدير نموذج جاهز للاستخدام داخل Docker (ملف محلي)

السكربت:

src/churn/pipelines/retrain.py

تشغيله:

python -m src.churn.pipelines.retrain

أو عبر Makefile: make retrain

مخرجاته:

Dataset: data/processed/dataset_full_v2.parquet

نموذج للتشغيل داخل Docker/API: models/baseline_logreg.joblib

MLflow run جديد (مثال حديث): cb17588b611745038036c4b7b34bbb69

5.3 جدولة التشغيل (اقتراح عملي)

تشغيل أسبوعي/نصف شهري حسب حجم البيانات.

يمكن جدولة السكربت عبر Cron في بيئة التشغيل، أو عبر CI/CD عند توفر مصدر البيانات.

6) التقديم عبر API والتغليف (FastAPI + Docker + جودة)
6.1 API (FastAPI)

تم تقديم النموذج عبر FastAPI:

GET /health للتأكد من جاهزية الخدمة ومعرفة model_path و threshold.

POST /predict لاستقبال features (user-level) وإرجاع:

p_churn: احتمال الانسحاب

decision: قرار ثنائي حسب العتبة

model_path: مسار النموذج المحمّل

ملف الـAPI:

src/churn/api/app.py

ملاحظة تصميم: لأن الحل يعتمد على features user-level، فالـAPI في هذا النطاق يستقبل features جاهزة (أسهل للتكليف). بناء طبقة استخراج features مباشرة من event logs عند الطلب يحتاج خدمة/طبقة تجميع إضافية وغالبًا خارج نطاق التكليف.

6.2 Docker

تم إنشاء Dockerfile لتشغيل الـAPI في بيئة موحدة.
يعتمد التشغيل داخل Docker على نموذج محلي مُصدَّر (models/baseline_logreg.joblib) لتفادي الاعتماد على mlruns داخل الصورة.

Dockerfile: Dockerfile

dockerignore: .dockerignore

أوامر التشغيل:

بناء الصورة: docker build -t churn-ml:latest .

تشغيل الخدمة: docker run --rm -p 8000:8000 churn-ml:latest

6.3 جودة الكود وMakefile

تم إضافة أدوات ضبط الجودة:

ruff + black + pre-commit

وتم توفير Makefile لأوامر موحدة:

make lint

make format

make train

make threshold

make retrain

make api

7) تتبع التجارب (MLflow)

تم دمج MLflow للتتبع محليًا عبر mlruns/ مع تسجيل:

إعدادات التجربة (dataset/model params)

المقاييس (PR-AUC/ROC-AUC/F1/Recall@K)

حفظ النموذج كـartifact داخل MLflow

أمثلة Runs:

Run سابق: fad3133aa1e34fbe83970dacf5d30a2e

Run ناتج عن retrain (حديث): cb17588b611745038036c4b7b34bbb69

ملاحظة: عند تشغيل make retrain يتم إنشاء Run جديد تلقائيًا، وفي نفس الوقت يتم تحديث النموذج المحلي داخل models/ لاستخدامه مباشرة في Docker/API.

فتح واجهة MLflow:

mlflow ui --backend-store-uri ./mlruns --port 5000

8) المراقبة والانحراف (Data Drift / Concept Drift)
**ما تم تنفيذه داخل المشروع:**
- تم بناء فحص Data Drift باستخدام PSI وحفظ تقارير تلقائية في `reports/monitoring/drift_report.json` (مع baseline في `reports/monitoring/baseline_stats.json`).
- تم بناء فحص Performance Drift يحسب PR-AUC/ROC-AUC وRecall@10%/20% للنموذج المصدّر، ويحفظ النتائج في `reports/monitoring/perf_report.json`.

8.1 Data Drift (انحراف البيانات)

اقتراح مراقبة تغيّر توزيع الميزات مع الوقت، مثل:

n_nextsong_30d, ads_rate, thumbs_up_rate, n_active_days_30d

آلية بسيطة:

حساب إحصاءات أسبوعية/شهرية ومقارنتها بخط أساس (training baseline)

استخدام PSI أو KS-test على الميزات الرقمية

إطلاق تنبيه إذا تجاوزت drift thresholds

8.2 Concept Drift / Performance Drift (انحراف الأداء)

متابعة PR-AUC وRecall@K على فترة حديثة

إذا هبطت المقاييس بشكل واضح:

إعادة تدريب

أو مراجعة تعريف churn/الأفق/الميزات

9) التحديات والتحسينات المقترحة
9.1 تحديات واجهتني

تعريف churn في event logs قد يكون غامضًا عادةً، لكن توفر حدث صريح (Cancellation Confirmation) سهّل الموضوع.

عدم توازن الفئات موجود، لذا كان لازم اختيار مقاييس مناسبة.

خطورة تسرب البيانات عالية في الـevent logs، وتم التعامل معها بتصميم cutoff/lookback/horizon.

عينة المستخدمين ليست ضخمة (383 في full)، لذا اختيار baseline واضح كان مفيدًا قبل tuning ثقيل.

9.2 تحسينات مستقبلية

ميزات زمنية أكثر:

متوسط الفاصل بين الجلسات

اتجاه النشاط (trend) في آخر أسبوعين

“recency” لآخر نشاط

تجارب ضبط لنماذج غير خطية (LightGBM/XGBoost/CatBoost) مع tuning منهجي

تحسين استراتيجية الاستهداف:

Top-K targeting كمنتج نهائي بدل threshold ثابت

أو اختيار threshold حسب تكلفة FP/FN

توسعة المراقبة لتصبح لوحة Dashboard بسيطة

مخرجات قابلة للتتبع (Artifacts)

Schema + عينة: reports/schema_mini.json

Dataset mini v1: data/processed/dataset_mini_v1.parquet

Dataset mini v2: data/processed/dataset_mini_v2.parquet

Dataset full v2: data/processed/dataset_full_v2.parquet

Threshold sweep: reports/threshold_sweep_full.csv

نموذج Docker/API: models/baseline_logreg.joblib

تتبع التجارب: mlruns/

قائمة تحقق التشغيل (Reproducibility Checklist)

تفعيل البيئة:

source .venv/bin/activate

بناء dataset الكامل:

python -m src.churn.data.build_dataset_full_v2

تدريب baseline وتسجيل MLflow:

python -m src.churn.models.train_baseline data/processed/dataset_full_v2.parquet

ضبط العتبة:

python -m src.churn.models.tune_threshold

إعادة التدريب الدوري:

python -m src.churn.pipelines.retrain

أو make retrain

تشغيل API محليًا:

make api

أو uvicorn src.churn.api.app:app --host 0.0.0.0 --port 8000 --reload

تشغيل Docker:

docker build -t churn-ml:latest .

docker run --rm -p 8000:8000 churn-ml:latest