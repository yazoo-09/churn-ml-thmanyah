# تقرير توقع انسحاب العملاء (Customer Churn) — ثمانية

> **الخط المستخدم في التقرير:** IBM Plex Sans Arabic (OTF)  
> **مسار الخط داخل المشروع:** `assets/fonts/IBM-Plex-Sans-Arabic/`  
> *(أرفقت الخط داخل المشروع لضمان تطابق مخرجات التقرير محليًا وداخل Docker، خصوصًا عند تحويله إلى PDF.)*

---

## 1) نظرة عامة

### الهدف
بناء نموذج يتوقع المستخدمين الأكثر احتمالًا لإلغاء الاشتراك في منصة بث موسيقى تعمل بنظام الاشتراكات، اعتمادًا على سجلات الأحداث (Event Logs). الهدف العملي هو تمكين فرق الـRetention من استهداف شريحة صغيرة من المستخدمين “الأعلى مخاطرة” بإجراءات مناسبة.

### ملخص تنفيذي
- البيانات عبارة عن **سجلات أحداث** (Events) لكل مستخدم، مع عمود وقت `ts` وعمود نوع الحدث `page`.  
- تم تعريف الانسحاب (Churn) باستخدام حدث صريح ونهائي داخل السجلات: **`Cancellation Confirmation`**.  
- لتجنب تسرب البيانات، تم اعتماد نهج زمني: **Cutoff لكل مستخدم** + ميزات من نافذة **30 يومًا** قبل الـCutoff + Label لأفق **14 يومًا** بعده.  
- كنقطة انطلاق، تم تدريب Logistic Regression مع موازنة الفئات وتقييمه بمقاييس مناسبة لعدم توازن الفئات (PR-AUC وRecall@K).  
- تم دمج MLflow لتتبع التجارب وتسجيل المعلمات والنتائج وحفظ النماذج.

---

## 2) فهم البيانات وتعريف الانسحاب (Churn Definition)

### 2.1 بنية البيانات (Schema)
البيانات على شكل JSON event logs. أهم الأعمدة المستخدمة:
- `userId`: معرف المستخدم
- `ts`: وقت الحدث (BIGINT) وتم التعامل معه كوقت بالميلي ثانية وتحويله إلى Timestamp
- `page`: نوع الحدث/الصفحة (مثل: `NextSong`, `Login`, `Logout`, ...)

النسخة المصغرة (mini) تحتوي:
- **286,500** حدثًا
- **18** عمودًا  
تم حفظ schema وعينة بيانات في: `reports/schema_mini.json`.

### 2.2 تعريف الانسحاب
اخترت تعريف churn بناءً على حدث صريح ونهائي داخل السجلات:
- **المستخدم يُعتبر منسحبًا إذا ظهر لديه الحدث `Cancellation Confirmation`.**

يوجد أيضًا أحداث “نية/إشارة” قد تسبق الانسحاب:
- `Cancel`, `Downgrade`, `Submit Downgrade`  
هذه الأحداث لا تُستخدم كـLabel، لكنها يمكن أن تكون ميزات قوية **بشرط** أن تكون قبل لحظة التنبؤ (cutoff) لتجنب التسرب.

---

## 3) إعداد البيانات ومنع تسرب البيانات (Leakage)

### 3.1 لماذا التسرب خطر هنا؟
لأن البيانات على شكل timeline؛ أي ميزات تُحسب من أحداث حصلت بعد لحظة التنبؤ ستعطي النموذج “معلومة مستقبلية” وترفع الأداء بشكل مضلل. لذلك التصميم الزمني هو جزء أساسي من الحل.

### 3.2 استراتيجية القطع الزمني (Cutoff) والنوافذ
اعتمدت التصميم التالي:
- **Lookback Window = 30 يومًا**: بناء الميزات من آخر 30 يوم قبل cutoff.
- **Prediction Horizon = 14 يومًا**: التنبؤ هل سيؤكد الإلغاء خلال 14 يومًا بعد cutoff.

**تحديد cutoff_time لكل مستخدم:**
- إذا لدى المستخدم `Cancellation Confirmation`:
  - `cutoff_time = churn_confirm_time - 14 days`
- إذا لم يملك:
  - `cutoff_time = last_event_time - 14 days`

**تحديد Label:**
- `label_churn_14d = 1` إذا حدث `Cancellation Confirmation` خلال `(cutoff_time, cutoff_time + 14 days]`
- خلاف ذلك `0`

بهذه الطريقة، كل الميزات تُحسب من الماضي فقط، والـLabel من المستقبل ضمن الأفق المحدد.

### 3.3 بناء datasets (Artifacts)
تم بناء datasets على مستوى المستخدم وحفظها بصيغة parquet:

- **mini v1** (counts فقط — للتأكد من صحة المنهج):
  - `data/processed/dataset_mini_v1.parquet`
  - users = **196**
  - churn positives = **37** (~18.9%)

- **mini v2** (ميزات أقوى):
  - `data/processed/dataset_mini_v2.parquet`

- **full v2** (للتدريب الأقرب للواقع):
  - `data/processed/dataset_full_v2.parquet`
  - users = **383**
  - churn positives = **67** (~17.5%)

### 3.4 سجل القرارات (Decision Log)
- **تعريف churn:** اخترت `Cancellation Confirmation` لأنه حدث نهائي وصريح ويقلل الغموض مقارنةً بتعريفات inactivity.
- **منع التسرب:** ميزات تُحسب فقط من أحداث قبل `cutoff_time`، والـLabel يعتمد على أحداث بعده ضمن horizon.
- **Lookback=30 يوم:** لالتقاط سلوك حديث (نشاط/تفاعل/تنوع) بدلًا من تاريخ بعيد قد لا يعكس الوضع الحالي.
- **Horizon=14 يوم:** أفق عملي لإجراءات retention.
- **مقاييس التقييم:** PR-AUC وRecall@K لأنها مناسبة عند عدم توازن الفئات واستهداف top-K.
- **Baseline model:** Logistic Regression كنقطة انطلاق سريعة وواضحة وقابلة للتفسير.

---

## 4) النمذجة والتقييم

### 4.1 النموذج الأساسي (Baseline)
بدأت بنموذج **Logistic Regression** لأنه:
- سريع وسهل التفسير (baseline واضح)
- يساعد على التأكد أن الـpipeline صحيح قبل الانتقال لنماذج أعقد
- مناسب كبداية للـtabular features

تم استخدام:
- Median Imputation لمعالجة القيم المفقودة (ظهرت فقط في `avg_song_len_30d` لبعض المستخدمين الذين لا يملكون `NextSong` ضمن النافذة)
- StandardScaler
- `class_weight="balanced"`
- 5-Fold Stratified CV

### 4.2 المقاييس المستخدمة ولماذا
مع عدم توازن الفئات، الاعتماد على Accuracy غير مفيد. ركزت على:
- **PR-AUC (Average Precision)** كمقياس أساسي
- ROC-AUC كمؤشر إضافي
- Precision/Recall/F1
- **Recall@K** لأن السيناريو الواقعي غالبًا يستهدف أعلى شريحة مخاطرة (مثل top 10% أو top 20%).

### 4.3 نتائج وتحسن الميزات (mini)
تمت مقارنة نسختين من الميزات:

- **v1 (counts فقط) على mini:**
  - ROC-AUC ≈ 0.584
  - PR-AUC ≈ 0.322
  - F1 ≈ 0.274
  - Recall@20% ≈ 0.243

- **v2 (تنوع + نسب + “recent intent” + Imputer) على mini:**
  - ROC-AUC ≈ 0.665
  - PR-AUC ≈ 0.342
  - F1 ≈ 0.389
  - Recall@20% ≈ 0.379

التحسن يشير إلى أن ميزات السلوك (نسب/تنوع/إشارات قريبة من cutoff) أكثر فائدة من العدّ الخام للأحداث.

### 4.4 نتائج baseline على full (الأقرب للواقع)
على `dataset_full_v2.parquet`:
- ROC-AUC ≈ **0.598**
- PR-AUC ≈ **0.277**
- F1 ≈ **0.329**
- Recall@20% ≈ **0.301**
- Recall@10% ≈ **0.135**

### 4.5 تحليل أخطاء مبسّط (Error Analysis)
تم إجراء تحليل أخطاء على نسخة mini لمعرفة طبيعة FP/FN. لوحظ أن false positives كانت كثيرة نسبيًا، وهذا متوقع لأن:
- التنبؤ ضمن أفق 14 يوم قد يصنف مستخدمين “مخاطرين” لكن لا ينسحبون ضمن الأفق بالضبط.
- بعض الميزات تعكس “ضيق/انزعاج” مثل الإعلانات أو تغيّر السلوك، لكنها لا تعني إلغاء مؤكد خلال 14 يوم.

### 4.6 تجربة نموذج غير خطي
تمت تجربة **CatBoostClassifier** كنموذج غير خطي على full v2، لكن في هذه المرحلة لم يتفوق على baseline (انخفضت PR-AUC وF1)، لذلك اعتمدت Logistic Regression كنقطة انطلاق مستقرة، مع قابلية العودة لنماذج غير خطية بعد تحسين الميزات أو الضبط.

### 4.7 ضبط عتبة القرار (Threshold Tuning)
تم اختبار عدة thresholds باستخدام احتمالات Out-of-Fold لتجنب التحيز.

- أفضل عتبة حسب **F1** كانت **0.50**:
  - Precision ≈ 0.246
  - Recall ≈ 0.493
  - F1 ≈ 0.328

كما أن خفض العتبة يرفع الاستدعاء بشكل كبير (مفيد إذا الهدف “التقاط أكبر عدد من churn” مقابل زيادة الإنذارات):
- threshold 0.40 يعطي Recall ≈ 0.746 لكن سيصنف نسبة أكبر كـhigh-risk.

تم حفظ sweep كامل في: `reports/threshold_sweep_full.csv`.

---

## 5) إعادة التدريب الدوري (Retraining)

### 5.1 لماذا نحتاج إعادة تدريب؟
في منتجات الاشتراكات يتغير سلوك المستخدمين مع الوقت (المواسم، حملات تسويق، تغيّر المحتوى، تغيّر تجربة المنتج). لذلك نحتاج تحديث دوري للميزات/النموذج.

### 5.2 استراتيجية إعادة التدريب المقترحة
- جدولة إعادة تدريب أسبوعية/نصف شهرية (حسب حجم البيانات وتغيرها).
- إعادة بناء dataset بنفس تعريف churn والنوافذ (lookback/horizon ثابتة).
- تقييم الأداء على فترة “حديثة” منفصلة زمنيًا قبل اعتماد النموذج.
- حفظ النسخ في MLflow مع tags تشير إلى تاريخ البيانات.

### 5.3 آلية التشغيل (مقترح عملي)
- Script: `python -m src.churn.pipelines.retrain`
- تشغيل عبر:
  - Cron داخل بيئة تشغيل
  - أو GitHub Actions (في حال توفرت البيانات/الاتصال)
- الناتج:
  - تسجيل Run جديد في MLflow
  - اختيار “أفضل نموذج” وفق PR-AUC وRecall@K
  - تحديث “Production model” (بشكل مضبوط عبر stage/alias في MLflow أو نسخة ثابتة محفوظة).

---

## 6) التقديم عبر API والتغليف (FastAPI + Docker + جودة)

### 6.1 API (FastAPI)
الهدف تقديم نموذج للتنبؤ عبر Endpoint واضح:
- `POST /predict`  
يستقبل JSON يمثل features (نفس أعمدة dataset) ويعيد:
- `p_churn` (احتمال churn)
- `decision` (حسب threshold المعتمد)
- `model_version` (من MLflow run id أو رقم نسخة)

**نقطة مهمة:** بما أن الـmodel مبني على features user-level، فالـAPI إما:
1) يستقبل features جاهزة (الأبسط والأوضح للتكليف)، أو  
2) يستقبل `userId` ويحتاج خدمة/طبقة تجميع أحداث لحظيًا (أكبر من نطاق التكليف عادة).

### 6.2 هيكلة المشروع (Packaging)
هيكلة مقترحة متوافقة مع أفضل الممارسات:
- `src/churn/data/` بناء البيانات
- `src/churn/models/` التدريب والتقييم
- `src/churn/api/` تطبيق FastAPI
- `src/churn/monitoring/` مراقبة drift والأداء
- `assets/fonts/` خط التقرير
- `reports/` مخرجات وتقارير وملفات مقارنة

### 6.3 Docker
تغليف المشروع لضمان بيئة تشغيل ثابتة:
- Dockerfile يثبت dependencies
- تشغيل API عبر uvicorn
- فصل مرحلة build عن runtime إذا لزم

### 6.4 جودة الكود
اعتماد أدوات:
- `ruff` للفحص والـlint
- `black` للتنسيق
- `pre-commit` لتطبيقها تلقائيًا
- `Makefile` لأوامر موحدة مثل:
  - `make format`
  - `make lint`
  - `make train`
  - `make api`

---

## 7) تتبع التجارب (MLflow)

تم دمج MLflow للتتبع محليًا عبر `mlruns/` مع تسجيل:
- إعدادات التجربة (dataset/model params)
- المقاييس (PR-AUC/ROC-AUC/F1/Recall@K)
- حفظ النموذج كـartifact داخل MLflow

مثال Run ID: `fad3133aa1e34fbe83970dacf5d30a2e`

> ملاحظة تشغيل: يمكن فتح UI عبر  
> `mlflow ui --backend-store-uri ./mlruns --port 5000`

---

## 8) المراقبة والانحراف (Data Drift / Concept Drift)

### 8.1 Data Drift (انحراف البيانات)
اقتراح مراقبة تغيّر توزيع الميزات مع الوقت، مثل:
- `n_nextsong_30d`, `ads_rate`, `thumbs_up_rate`, `n_active_days_30d`
آلية بسيطة:
- حساب إحصاءات أسبوعية/شهرية ومقارنتها بالـtraining baseline
- استخدام PSI أو KS-test على الميزات الرقمية
- إطلاق تنبيه إذا تجاوزت drift thresholds

### 8.2 Concept Drift / Performance Drift (انحراف الأداء)
- متابعة PR-AUC وRecall@K على شريحة زمنية حديثة
- إذا هبطت المقاييس بشكل واضح:
  - إعادة تدريب
  - أو مراجعة تعريف churn/الأفق/الميزات

---

## 9) التحديات والتحسينات المقترحة

### 9.1 تحديات واجهتني
- تعريف churn في event logs قد يكون غامضًا عادةً، لكن توفر حدث صريح (`Cancellation Confirmation`) سهّل الموضوع.
- عدم توازن الفئات موجود، لذا كان لازم اختيار مقاييس مناسبة.
- خطورة تسرب البيانات عالية في الـevent logs، وتم التعامل معها بتصميم cutoff/lookback/horizon.
- عينة المستخدمين ليست ضخمة (383 في full)، لذا اختيار baseline واضح كان مفيدًا قبل tuning ثقيل.

### 9.2 تحسينات مستقبلية
- ميزات زمنية أكثر:
  - متوسط الفاصل بين الجلسات
  - اتجاه النشاط (trend) في آخر أسبوعين
  - “recency” لآخر نشاط
- تجارب ضبط لنماذج غير خطية (LightGBM/XGBoost/CatBoost) مع tuning منهجي
- تحسين استراتيجية الاستهداف:
  - Top-K targeting كمنتج نهائي (بدل threshold ثابت)
  - أو اختيار threshold حسب تكلفة FP/FN
- توسعة المراقبة لتصبح لوحة Dashboard بسيطة

---

## مخرجات قابلة للتتبع (Artifacts)
- Schema + عينة: `reports/schema_mini.json`
- Dataset mini v1: `data/processed/dataset_mini_v1.parquet`
- Dataset mini v2: `data/processed/dataset_mini_v2.parquet`
- Dataset full v2: `data/processed/dataset_full_v2.parquet`
- Threshold sweep: `reports/threshold_sweep_full.csv`
- تتبع التجارب: `mlruns/` (مثال Run ID: `fad3133aa1e34fbe83970dacf5d30a2e`)

---

## قائمة تحقق التشغيل (Reproducibility Checklist)
1) تفعيل البيئة:
   - `source .venv/bin/activate`

2) بناء dataset الكامل:
   - `python -m src.churn.data.build_dataset_full_v2`

3) تدريب baseline وتسجيل MLflow:
   - `python -m src.churn.models.train_baseline data/processed/dataset_full_v2.parquet`

4) ضبط العتبة:
   - `python -m src.churn.models.tune_threshold`
