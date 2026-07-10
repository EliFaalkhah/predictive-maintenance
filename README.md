<div dir="rtl" style="text-align: right; font-family: Tahoma, Geneva, sans-serif; line-height: 1.8;">

# 🛠️ پروژه نگهداری و تعمیرات پیش‌بینانه (Predictive Maintenance)

این پروژه یک سیستم **دسته‌بندی چندکلاسه (Multiclass Classification)** برای پیش‌بینی و تشخیص نوع خرابی ماشین‌آلات صنعتی بر اساس داده‌های سنسورها است. معماری این پروژه به صورت ماژولار و آماده برای قرارگیری در محیط عملیاتی (Production-Ready) طراحی شده است.

---

## 📂 ساختار پروژه

/Project-1-predictive
├── model/
│   ├── predictive_maintenance_model.pkl   # مدل آموزش‌دیده جنگل تصادفی
│   └── scaler.pkl                         # اسکیلر ذخیره شده MinMaxScaler
├── src/
│   ├── __init__.py
│   ├── preprocess.py                      # مهندسی ویژگی‌ها و پیش‌پردازش داده‌ها
│   └── predict.py                         # کلاس استنتاج و پیش‌بینی روی داده‌های جدید
├── ai4i2020.csv                           # مجموعه داده خام سنسورها
├── train.py                               # اسکریپت آموزش مدل و ذخیره فایل‌های pkl
├── test_inference.py                      # تست استنتاج مدل با یک داده فرضی
└── requirements.txt                       # کتابخانه‌های مورد نیاز پروژه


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


---

## 🛠️ نحوه راه‌اندازی و اجرا

### ۱. نصب وابستگی‌ها
ابتدا کتابخانه‌های مورد نیاز را با دستور زیر نصب کنید:

pip install -r requirements.txt

### ۲. آموزش مدل (Training)
برای پردازش داده‌ها، بالانس کردن کلاس‌ها با SMOTE، آموزش مدل Random Forest و ذخیره فایل‌های مدل، دستور زیر را اجرا کنید:

python train.py

### ۳. تست استنتاج مدل (Inference)
برای تست عملکرد مدل روی داده‌های خام یک سنسور فرضی به صورت Real-time:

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

   
