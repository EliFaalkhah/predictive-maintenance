<div dir="rtl" style="text-align: right; font-family: Tahoma, Geneva, sans-serif; line-height: 1.8;">

# 🛠️ پروژه نگهداری و تعمیرات پیش‌بینانه (Predictive Maintenance)

این پروژه یک سیستم **دسته‌بندی چندکلاسه (Multiclass Classification)** برای پیش‌بینی و تشخیص نوع خرابی ماشین‌آلات صنعتی بر اساس داده‌های سنسورها است. معماری این پروژه به صورت ماژولار و آماده برای قرارگیری در محیط عملیاتی (Production-Ready) طراحی شده است.

---

## 📂 ساختار پروژه
```text
Project-1-predictive/
├── model/
│   ├── predictive_maintenance_model.pkl  # مدل آموزش‌دیده جنگل تصادفی
│   └── scaler.pkl                        # اسکیلر MinMaxScaler ذخیره شده
├── src/
│   ├── __init__.py
│   ├── preprocess.py                     # مهندسی ویژگی‌ها و پیش‌پردازش داده‌ها
│   └── predict.py                        # کلاس استنتاج و پیش‌بینی روی داده‌های جدید
├── ai4i2020.csv                          # مجموعه داده خام سنسورها
├── train.py                              # اسکریپت آموزش مدل و ذخیره فایل‌های pkl
├── test_inference.py                     # تست استنتاج مدل با یک داده فرضی
└── requirements.txt                      # کتابخانه‌های مورد نیاز پروژه

---

## 🧠 مهندسی ویژگی‌ها (Feature Engineering)

برای بالا بردن دقت مدل، ویژگی‌های فیزیکی زیر از روی متغیرهای سنسورها فرمول‌نویسی و استخراج شده‌اند:

۱. **توان مصرفی دستگاه ($Power$):**
$$\text{Power} = \text{Rotational speed [rpm]} \times \text{Torque [Nm]}$$

۲. **استهلاک بر اساس توان ($Power\ wear$):**
$$\text{Power wear} = \text{Power} \times \text{Tool wear [min]}$$

۳. **اختلاف دمای فرآیند و محیط ($Temperature\ difference$):**
$$\text{Temperature difference} = \text{Process temperature [K]} - \text{Air temperature [K]}$$

۴. **دمای نسبی بر اساس توان ($Temperature\ power$):**
$$\text{Temperature power} = \frac{\text{Temperature difference}}{\text{Power} + 10^{-5}}$$
*(مقدار $10^{-5}$ برای جلوگیری از خطای تقسیم بر صفر اضافه شده است).*

---

## 🛠️ نحوه راه‌اندازی و اجرا

### ۱. نصب وابستگی‌ها
ابتدا کتابخانه‌های مورد نیاز را با دستور زیر نصب کنید:
bash
pip install -r requirements.txt

### ۲. آموزش مدل (Training)
برای پردازش داده‌ها، بالانس کردن کلاس‌ها با SMOTE، آموزش مدل Random Forest و ذخیره فایل‌های مدل، دستور زیر را اجرا کنید:
bash
python train.py

### ۳. تست استنتاج مدل (Inference)
برای تست عملکرد مدل روی داده‌های خام یک سنسور فرضی به صورت Real-time:
bash
python test_inference.py

---

## 📊 کلاس‌های خروجی مدل (Target Classes)
مدل قادر به تشخیص ۵ وضعیت زیر با درصد اطمینان (Confidence) مشخص است:
- **کد 0:** Normal (کارکرد عادی)
- **کد 1:** TWF (خرابی ابزار)
- **کد 2:** HDF (عدم دفع حرارت)
- **کد 3:** PWF (قطعی برق)
- **کد 4:** OSF (فشار مضاعف)

*(نکته: کلاس RNF یا خرابی‌های تصادفی به دلیل عدم وابستگی فیزیکی به سنسورها از فرآیند آموزش حذف شده است).*

</div>


---

### 💡 نسخه انگلیسی برای گیت‌هاب (GitHub README)
اگر قصد دارید پروژه را روی گیت‌هاب آپلود کنید، پیشنهاد می‌کنم برای رزومه خود از یک README انگلیسی استفاده کنید. در صورت تمایل می‌توانید محتوای زیر را در `README.md` گیت‌هاب قرار دهید:

```markdown
# 🛠️ Predictive Maintenance Multiclass Classification Project

This project delivers a production-ready **Multiclass Classification** pipeline to predict and diagnose machinery failures based on real-time sensor telemetry. 

## 📂 Project Structure
* `src/preprocess.py`: Handles feature engineering & standard formatting.
* `src/predict.py`: The `FailurePredictor` class used for production inference.
* `train.py`: Data pipeline that balances classes using SMOTE, trains a Random Forest Classifier, and exports serialized models.
* `test_inference.py`: Simulates real-time telemetry inputs to verify the model.

## 🧠 Engineered Features
To enhance model sensitivity, the following thermodynamic and mechanical features were created:
* **Power ($Power$):**
$$\text{Power} = \text{Rotational speed [rpm]} \times \text{Torque [Nm]}$$
* **Power Wear ($Power\ wear$):**
$$\text{Power wear} = \text{Power} \times \text{Tool wear [min]}$$
* **Temperature Difference ($\Delta T$):**
$$\Delta T = \text{Process temperature [K]} - \text{Air temperature [K]}$$
* **Temperature Power Ratio ($Ratio$):**
$$\text{Ratio} = \frac{\Delta T}{\text{Power} + 10^{-5}}$$

## 🚀 Getting Started

1. **Install requirements:**
```bash
   pip install -r requirements.txt
   
