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
```

تُكتب الكلمات العربية بالحروف المنفصلة الأساسية (28 حرفاً) دون تشكيل. تبقى القائمة كما هي حتى إعادة تشغيل التطبيق. عند اختيار `auto` دون ملف مخصّص، يستطيع التطبيق الانتقال بين قائمتي المثال عند تبديل الورقة.

## التحقق دون نافذة

```powershell
& $py -m unittest discover -s Tests -v
& $py -m ar_wordsearch --source Tests/Images --headless --output artifacts/validation/images --metrics artifacts/validation/images.json
& $py -m ar_wordsearch --source Tests/Videos --headless --metrics artifacts/validation/videos.json
& $py -m ar_wordsearch --source Tests/Videos/V04_Rotation.mp4 --headless --output artifacts/validation/rotation.mp4
& $py Tests/evaluate.py
```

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

## أزرار التحكم

اضغط المفاتيح داخل نافذة البرنامج باستخدام لوحة مفاتيح إنجليزية.

| المفتاح | الوظيفة |
|---|---|
| `F` | التبديل بين البحث بخط مستقيم (الافتراضي) والمسار الحر بين الخلايا المتجاورة |
| `N` | عرض المسار التالي لكل كلمة في الوضع الحر، أو فتح الملف التالي في الوضع المستقيم |
| `A` | التبديل بين عرض مسار واحد وكل المسارات لكل كلمة في الوضع الحر |
| `]` | فتح الملف التالي في المجلد |
| `P` | فتح الملف السابق في المجلد |
| `Space` | إيقاف الفيديو أو بث الكاميرا مؤقتًا واستئنافه |
| `R` | إعادة اكتشاف الشبكة وقراءة الحروف |
| `M` | عكس الصورة أفقيًا أو إلغاء العكس |
| `D` | إظهار حدود الشبكة وبيانات المعالجة أو إخفاؤها |
| `B` | التبديل بين النتيجة والصورة الثنائية المستخدمة للكشف |
| `S` | حفظ لقطة للنتيجة في `artifacts/t1/snapshots` |
| `Q` أو `Esc` | الخروج |