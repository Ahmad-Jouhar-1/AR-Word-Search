# AR Word Search Solver

نظام واقع معزز لحل ألغاز البحث عن الكلمات باللغتين الإنجليزية والعربية على الصور والفيديو والكاميرا. يستخدم خوارزميات الرؤية الحاسوبية التقليدية (OpenCV وNumPy) وقوالب حروف ثابتة. لا يحتاج إلى نموذج مدرّب أو اتصال بالإنترنت.

## التشغيل

من مجلد المشروع في PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$py = ".\.venv\Scripts\python.exe"
& $py -m ar_wordsearch --source 0
& $py -m ar_wordsearch --source Examples/English/example_1.png --lang en
& $py -m ar_wordsearch --source Examples/Arabic/example.png --lang ar
& $py -m ar_wordsearch --source Tests/Videos/V24_Language_Switching.mp4
& $py -m ar_wordsearch --source Tests/Images
```

يمكن استخدام بيئة `.venv` الموجودة مباشرة إذا كانت الاعتماديات مثبتة. الوضع الافتراضي `--lang auto` يختار اللغة تلقائياً من قراءة الحروف والكلمات. يدعم `--lang en` و`--lang ar` لتحديد لغة معينة. قوائم المثال موجودة في `Examples/English/words_1.txt` و`Examples/Arabic/words.txt`.

للغز جديد، ضع الكلمات في ملف UTF-8، كلمة واحدة في كل سطر، ثم مرّر مساره:

```powershell
& $py -m ar_wordsearch --source 0 --lang en --words words.txt
# ?????? words.txt ????? ????? ????? ??????
```

تُكتب الكلمات العربية بالحروف المنفصلة الأساسية (28 حرفاً) دون تشكيل. تبقى القائمة كما هي حتى إعادة تشغيل التطبيق. عند اختيار `auto` دون ملف مخصّص، يستطيع التطبيق الانتقال بين قائمتي المثال عند تبديل الورقة.

## التحكم

| المفتاح | الوظيفة |
|---|---|
| `N` / `P` | الملف التالي / السابق داخل المجلد (يشمل المجلدات الفرعية) |
| `Space` | إيقاف / استئناف الفيديو أو الكاميرا |
| `R` | إعادة اكتشاف الشبكة وإعادة قراءة الحروف |
| `M` | تصحيح انعكاس الكاميرا (`--mirror` عند بدء التشغيل) |
| `D` | إظهار حدود الشبكة وبيانات المعالجة (`--debug` عند بدء التشغيل) |
| `B` | عرض آخر قناع ثنائي للكشف |
| `S` | حفظ لقطة من الناتج في `artifacts/t1/snapshots` |
| `Q` / `Esc` | خروج |

## التحقق دون نافذة

```powershell
& $py -m unittest discover -s Tests -v
& $py -m ar_wordsearch --source Tests/Images --headless --output artifacts/validation/images --metrics artifacts/validation/images.json
& $py -m ar_wordsearch --source Tests/Videos --headless --metrics artifacts/validation/videos.json
& $py -m ar_wordsearch --source Tests/Videos/V04_Rotation.mp4 --headless --output artifacts/validation/rotation.mp4
& $py Tests/evaluate.py
```

`--output` يكتب صورة أو فيديو معالجة، أو مجلداً للنواتج عند معالجة مجلد وسائط. `--metrics` يحفظ إحصاءات JSON لكل ملف، بما فيها زمن المعالجة والحالات واللغة وعدد الكلمات المكتشفة. قياس FPS في الوضع غير الرسومي يشمل المعالجة والإسقاط ورسم شريط الحالة؛ زمن قراءة الفيديو وعرض النافذة وحفظ الملف خارج هذا القياس.

## بنية النظام

| الملف | الدور |
|---|---|
| `T1.py` | مصدر موحّد للوسائط، تصغير إطار الكشف، معادلة الإضاءة، استخراج الحبر |
| `T2.py` | رباعيات من الحدود وخطوط Hough، انتظام إسقاط الحبر، استنتاج الأبعاد، مصفوفة التحويل وخريطة الخلايا والجيران |
| `T3.py` | فصل الحروف، مطابقة NCC مع قوالب متعددة وأعداد الثقوب، اختبار الدورانات والبحث في الاتجاهات الثمانية |
| `B1.py` | مطابقة جسم الحرف العربي والنقاط مع دعم المطابقة الكاملة للحرف |
| `T4.py` | حالات SEARCH وLOCK وREAD وTRACK وLOST، Lucas–Kanade أمامي/عكسي وRANSAC، تصويت الحروف والكلمات، إعادة الاستحواذ |
| `T5.py` | إسقاط الخطوط الشفافة، تنعيم الموضع، تصحيح إزاحات الانحناء البسيط، قناع الحجب، شريط الحالة |
| `main.py` / `__main__.py` | نقطة تشغيل واحدة وواجهة سطر الأوامر |
| `Tests/test_solver.py` | اختبارات الانحدار للمسارات والمصفوفة الجديدة والربط والتتبّع |
| `Tests/evaluate.py` | تجارب وقياسات قابلة لإعادة التشغيل |

يبحث T3 عن المسارات المطابقة تماماً أولاً ثم يستخدم أفضل ثلاثة احتمالات عند الالتباس. تدل علامة `?` في الشريط على كلمة وُجدت مع شك. حالة `PARTIAL` في الصور تعني أن ما ظهر من الشبكة فقط أمكن قياسه. عند حجب الحروف، ينتظر النظام ظهور معلومات كافية ويمنع رسم الخط على الجسم الحاجب. يتتبّع التطبيق ورقة واحدة في كل لحظة، وعند فقدانها ينتقل إلى ورقة أخرى متاحة.

توجد القوالب في `artifacts/t3` و`artifacts/b1`، وتوجد التجارب التاريخية في `Notebooks`. ملف `T6.py` هو المهمة الاختيارية المنفصلة. نتائج التحقق الحديثة في `artifacts/validation`، والتقرير في `project_report.pdf`.
