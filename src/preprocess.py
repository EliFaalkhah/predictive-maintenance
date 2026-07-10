import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    این تابع داده‌های خام را گرفته و ویژگی‌های فیزیکی جدید را مهندسی می‌کند.
    """
    df = df.copy()

    # محاسبه ویژگی‌های فیزیکی جدید
    df['Power'] = df['Rotational speed [rpm]'] * df['Torque [Nm]']
    df['Power wear'] = df['Power'] * df['Tool wear [min]']
    df['Temperature difference'] = df['Process temperature [K]'] - df['Air temperature [K]']

    # جلوگیری از خطای تقسیم بر صفر با اضافه کردن یک مقدار بسیار کوچک $1e-5$
    df['Temperature power'] = df['Temperature difference'] / (df['Power'] + 1e-5)

    # مدیریت متغیر دسته‌ای Type (که مقادیر L، M و H دارد)
    # اگر این ستون در داده‌ها وجود داشت، آن را به get_dummies تبدیل می‌کنیم
    if 'Type' in df.columns:
        df = pd.get_dummies(df, columns=['Type'], drop_first=True)

    # اطمینان از وجود ستون‌های Type_L و Type_M (حتی اگر داده ورودی شامل آن‌ها نباشد)
    for col in ['Type_L', 'Type_M']:
        if col not in df.columns:
            df[col] = 0

    # ترتیب دقیق ستون‌ها که مدل بر اساس آن‌ها آموزش دیده است
    feature_order = [
        'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]',
        'Torque [Nm]', 'Tool wear [min]', 'Power', 'Power wear',
        'Temperature difference', 'Temperature power', 'Type_L', 'Type_M'
    ]

    # بازگرداندن دیتافریم با ترتیب ستون‌های استاندارد
    return df[feature_order]
