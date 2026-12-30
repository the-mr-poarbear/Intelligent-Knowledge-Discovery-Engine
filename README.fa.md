<div dir="rtl">

# موتور کشف دانش محلی (Local Knowledge Discovery Engine)

[English](./README.md) | **فارسی**

یک **اپلیکیشن دسکتاپ کاملاً محلی (Local-First)** برای ایندکس‌کردن اسناد روی کامپیوتر شخصی، جستجوی معنایی و کلیدواژه‌ای به زبان طبیعی و ارزیابی کیفیت بازیابی — **بدون آپلود فایل‌ها به هیچ سرویس خارجی**.

ساخته‌شده با **Tauri 2 (Rust)**، **React + TypeScript + Tailwind CSS** و بک‌اند ماژولار **Python** با ارتباط اختصاصی از طریق **stdio JSON-RPC 2.0** (بدون نیاز به اجرای دائم سرور HTTP).

> **نسخه موتور:** `0.6.0` · **وضعیت:** فازهای ۱ تا ۶ پیاده‌سازی شده‌اند (فاز ۷ — بسته‌بندی نصاب ویندوز در صف اجرا)

---

## قابلیت‌ها

### ۱. خط لوله ایندکس‌گذاری محلی (Indexing)
- افزودن و حذف پوشه‌های تحت نظر با فیلتر پسوند فایل‌ها، الگوهای استثنا (`exclude globs`)، اندازه چانک پیش‌فرض (`600`) و هم‌پوشانی (`120`).
- فرمت‌های پشتیبانی‌شده (معماری قابل توسعه `ParserRegistry`): `.pdf` (PyMuPDF)، `.docx` (`python-docx`)، `.md` / `.markdown`، `.txt` / `.log` / `.csv` / `.rst` (`charset-normalizer`).
- **تشخیص تغییر بر اساس هش محتوا (SHA-256)** — جلوگیری از پردازش تکراری فایل‌های بدون تغییر و تشخیص فایل‌های جدید، ویرایش‌شده، حذف‌شده، تغییرنام‌یافته (با حفظ `document_id`) و مستثنی‌شده.
- قابلیت **شروع، توقف موقت (Pause)، ادامه (Resume) و لغو (Cancel)**، جداسازی خطا برای هر فایل، تلاش مجدد برای فایل‌های ناموفق و بازیابی پس از کرش.
- **تب فایل‌های ایندکس‌شده** همراه با منوی سه‌نقطه (باز کردن فایل، نمایش در File Explorer، پنجره مشاهده چانک‌ها، ایندکس مجدد، امبدینگ مجدد، اجبار به امبدینگ، حذف از ایندکس) و دکمه **ایندکس مجدد مستثنی‌شده‌ها**.
- **بهینه‌سازی ویژه PDF و متن فارسی/RTL:**
  - حذف واترمارک اسکنرها (مثل CamScanner)، شماره صفحات تنها و هدر/فوترهای تکراری حاشیه صفحه.
  - تشخیص و اصلاح خودکار PDFهای فارسی با ذخیره معکوس (LTR) بدون به‌هم‌ریختن متن انگلیسی و اعداد.
  - شناسایی PDFهای دارای جدول `ToUnicode` خراب با خطای `CORRUPTED_TEXT_ENCODING` (با امکان اجبار دستی به ایندکس).
  - نرمال‌سازی حروف عربی/فارسی (`ي`/`ك` ← `ی`/`ک`، با حفظ نیم‌فاصله).

### ۲. مدل‌های امبدینگ محلی و ذخیره‌سازی برداری
- **SQLite** (حالت WAL + FTS5 BM25) **منبع حقیقت واحد (Source of Truth)** برای فراداده اسناد، وضعیت ایندکس، تنظیمات و تاریخچه ارزیابی است.
- **Qdrant (ذخیره‌سازی محلی)** برای نگهداری بردارهای مشتق‌شده و کاملاً قابل بازسازی به تفکیک هر پروفایل مدل.
- **مدل‌های سبک ONNX INT8 بدون نیاز به نصب PyTorch** (پیشنهادی برای CPU و فضای دیسک محدود):

| مدل | بک‌اند | حجم تقریبی | بُعد بردار | زبان‌ها |
| --- | --- | :---: | :---: | --- |
| `BGE-M3 (ONNX INT8)` *(پیش‌فرض)* | `onnxruntime` | ~570 MB | 1024 | بیش از ۱۰۰ زبان (فارسی عالی) |
| `Multilingual E5-Small (ONNX INT8)` | `onnxruntime` | ~120 MB | 384 | بیش از ۱۰۰ زبان (فارسی خوب) |
| `BGE-M3 (Full PyTorch)` | `sentence-transformers` (`[ai]`) | ~2.2 GB | 1024 | بیش از ۱۰۰ زبان (۸۱۹۲ توکن) |
| `Multilingual E5-Small` / `MiniLM-L12` / `BGE-Small EN` | `sentence-transformers` (`[ai]`) | 130–470 MB | 384 | جزئیات در Settings |

- دانلود در اولین استفاده با نوار پیشرفت و دکمه لغو (یا انتخاب پوشه مدل موجود روی سیستم) و عملکرد کاملاً آفلاین پس از آن.

### ۳. جستجوی ترکیبی و کشف اطلاعات (Hybrid Search)
- **حالت‌ها:** `Hybrid (RRF)`، `Semantic (Dense)` و `Keyword (BM25 / FTS5)`.
- **ادغام رتبه‌ای Reciprocal Rank Fusion (RRF)** با امکان تنظیم `k`، وزن برداری، وزن BM25 و **بازرتبه‌بندی اختیاری با Cross-Encoder** (`bge-reranker-v2-m3-onnx-int8` در صورت وجود محلی).
- **جریمه نرم برای چانک‌های خیلی کوتاه** (قابل تنظیم در Settings و غیرفعال خودکار در صورت فعال‌بودن Cross-Encoder) تا تیترها و تکه‌متن‌های کوتاه بی‌دلیل از پاراگراف‌های کامل جلو نزنند.
- **نوار فایل‌های هم‌نام (Matching Files)** برای جستجوی سریع بر اساس نام فایل (شامل PDFهای تصویری/`empty_text`) و وزن بالاتر نام فایل در BM25.
- **فیلترها و تجربه کاربری:** پوشه، پسوند فایل، بازه تاریخ ویرایش، سقف نتایج، نمایش زمان‌بندی هر مرحله، هایلایت امن کلیدواژه‌ها، پیش‌نمایش RTL (`dir="auto"`)، اسکرول خودکار به چانک منطبق و باز کردن مستقیم صفحه مرتبط در PDF.

### ۴. پایداری و پایش زنده فایل‌ها
- **پایش زنده با Watchdog** و تجمیع رویدادهای پشت‌سرهم (Debounce) جهت حذف فایل‌های موقت و چشم‌پوشی از تغییرات صرفاً زمانی بدون تغییر محتوا.
- **بررسی سبک سازگاری هنگام شروع برنامه** برای تشخیص تغییرات آفلاین بدون بازخوانی کامل همه فایل‌ها.
- **نوار اعلان تغییرات در انتظار** (`Update index` / `Dismiss` — فایل‌های جدید رد‌شده با وضعیت `excluded` ذخیره می‌شوند تا دوباره اعلان ندهند).
- **بررسی سلامت ایندکس و پاک‌سازی رکوردهای یتیم** در Qdrant و چانک‌های ثبت‌نشده SQLite.

### ۵. سیستم ارزیابی داخلی (Evaluation)
- قابل دسترس از **Overview → Evaluation** (و دکمه لینک‌شده در Settings) به‌علاوه ابزار خط فرمان `lkde-eval`.
- **دانلود درخواستی بنچمارک MIRACL-`fa`** (هیچ دیتاستی داخل نصاب برنامه قرار نمی‌گیرد):
  - انتخاب تعداد کوئری (`25 / 50 / 100`) و مسیر پوشه خروجی.
  - استریم مستقیم فایل‌های فشرده `miracl/miracl-corpus` در حافظه بدون ذخیره آرشیو روی دیسک.
  - تبدیل قطعی و پایدار (Deterministic) اسناد بر اساس هش SHA-256 به ترکیبی از فرمت‌های واقعی (`40% .txt`، `20% .md`، `20% .docx` و `20% .pdf`) به همراه فایل `manifest.json`.
- **دیتاست سفارشی:** تعریف کوئری‌های دلخواه و برچسب‌گذاری اسناد شخصی (`Exact = 2`، `Related = 1`).
- **دو حالت امتیازدهی:**
  - **Strict (QA):** فقط پاسخ‌های دقیق (`1` در برابر `0`).
  - **Discovery (Graded):** پاسخ دقیق `2`، سند مرتبط `1` و نامرتبط `0` — هم کشف موضوعی را می‌سنجد و هم در `NDCG@K` به رتبه بالاتر پاسخ دقیق امتیاز بیشتری می‌دهد.
- ثبت متریک‌های `Recall@K`، `Precision@K`، `MRR`، `NDCG@K`، تاخیر `p50`/`p95`، زمان امبدینگ، سرعت ایندکس‌گذاری، مصرف RAM (MB) و حجم دیسک در تاریخچه اجراها.

#### نمونه نتیجه واقعی روی CPU (`MIRACL-fa`، ۳۹ کوئری، ۳۴۷ سند چندفرمتی، بدون Reranker)
> `BGE-M3 (ONNX INT8)`، `chunk_size=600`، `chunk_overlap=120`، `Hybrid RRF + Short-Chunk Penalty`، `K=10`

| حالت امتیازدهی | Recall@10 | Precision@10 | MRR | NDCG@10 | تاخیر p50 / p95 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Strict (QA)** | `0.9821` | `0.1692` | `0.7308` | `0.7842` | `60.5 / 69.7 ms` |
| **Discovery (Graded)** | `0.9262` | `0.6821` | `1.0000` | `0.8808` | `61.6 / 66.8 ms` |

---

## معماری کلی

</div>

```text
React + TypeScript + Tailwind UI  (4 sidebar sections: Overview, Indexing, Search, Settings)
               │  Tauri invoke() / lkde://event
               ▼
Tauri 2 Rust Host (src-tauri/)
  • Sidecar supervisor + Windows Job Object orphan guard
  • Native file dialogs & safe OS opener (exact PDF page jump)
               │  newline-delimited JSON-RPC 2.0 over stdio pipes
               ▼
Python Engine (engine/lkde/)
  ├── domain/          errors, models, data classes
  ├── ports/           interfaces (parser, chunker, embedding, vector_store, retrieval)
  ├── application/     engine, indexing, search, change_monitor, consistency, evaluation
  └── infrastructure/  SQLite (WAL + FTS5), Qdrant local, parsers, chunker, ONNX embeddings,
                       retrieval (BM25, dense, RRF, reranker), Watchdog, evaluation exporter
```

<div dir="rtl">

### مسیر ذخیره‌سازی داده‌ها (ویندوز)
تمام داده‌های محلی در `%LOCALAPPDATA%\LocalKnowledgeDiscoveryEngine\` ذخیره می‌شوند:
- `db\lkde.sqlite` — پایگاه داده اصلی (اسناد، چانک‌ها، FTS5، کارها، تنظیمات و اجراهای ارزیابی)
- `qdrant\` — بردارهای محلی (قابل بازسازی)
- `models\` — مدل‌های امبدینگ و Reranker محلی
- `logs\engine.log` — لاگ‌های ساختاریافته JSON چرخشی

---

## راهنمای اجرا و توسعه

### پیش‌نیازها
- **Windows 10/11**
- **Python 3.11+** (محیط مجازی در `engine\.venv`)
- **Node.js 20+** و **npm**
- **Rust (`cargo` / `rustc`)** و MSVC Build Tools برای Tauri 2

### ۱. راه‌اندازی و تست بک‌اند Python
</div>

```powershell
cd engine
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[onnx,dev]"
.\.venv\Scripts\python.exe -m pytest -v
```

<div dir="rtl">

### ۲. نصب وابستگی‌ها و بیلد فرانت‌اند
</div>

```powershell
npm install
npm run build
```

<div dir="rtl">

### ۳. اجرای اپلیکیشن دسکتاپ
</div>

```powershell
npm run tauri dev
```

<div dir="rtl">

*(اختیاری)* اجرای تست‌های Rust (وقتی `tauri dev` متوقف است تا قفل پوشه `target` آزاد باشد):
</div>

```powershell
cargo test --manifest-path src-tauri\Cargo.toml
```

<div dir="rtl">

### ۴. ابزار ارزیابی خط فرمان (CLI)
</div>

```powershell
engine\.venv\Scripts\python.exe -m lkde.evaluation_cli --help
```

<div dir="rtl">

برای فعال‌سازی دستور مستقیم `lkde-eval`:
</div>

```powershell
engine\.venv\Scripts\pip.exe install --no-deps -e engine
lkde-eval list-datasets
```

<div dir="rtl">

---

## نقشه راه

- [x] **فاز ۱** — پایه دسکتاپ (Tauri 2، React، ارتباط محلی JSON-RPC روی stdio)
- [x] **فاز ۲** — ایندکس‌گذاری (کشف فایل، هش SHA-256، SQLite، پارسرها، چانک‌بندی)
- [x] **فاز ۳** — امبدینگ و ذخیره‌سازی برداری (مدل‌های BGE-M3 / ONNX INT8، Qdrant محلی)
- [x] **فاز ۴** — جستجو (برداری، BM25، ترکیبی RRF، Reranker اختیاری، پیش‌نمایش RTL، پرش به صفحه PDF)
- [x] **فاز ۵** — پایداری (Watchdog، بررسی سازگاری استارتاپ، ترمیم رکوردهای یتیم)
- [x] **فاز ۶** — ارزیابی و بهینه‌سازی (متریک‌ها، اکسپورتر MIRACL-`fa`، تاریخچه اجراها، `lkde-eval`)
- [ ] **فاز ۷** — بسته‌بندی ویندوز (نصاب NSIS و مدیریت محیط Python محلی)

### قابلیت‌های خارج از محدوده فعلی (فقط نقاط توسعه طراحی شده‌اند)
OCR و تشخیص دست‌خط فارسی، گراف دانش (Knowledge Graph)، GraphRAG و پرسش‌وپاسخ مبتنی بر LLM در نسخه فعلی پیاده‌سازی نشده‌اند، اما `ParserRegistry` و `SearchService.register_retriever()` برای افزودن آن‌ها در آینده بدون بازنویسی هسته سیستم آماده هستند.

</div>
