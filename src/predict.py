import joblib
import pandas as pd
import os
from src.preprocess import engineer_features

# کلاس‌های متغیر هدف چندکلاسه
CLASS_MAPPING = {
    0: "Normal (کارکرد عادی)",
    1: "TWF (خرابی ابزار)",
    2: "HDF (عدم دفع حرارت)",
    3: "PWF (قطعی برق)",
    4: "OSF (فشار مضاعف)"
}


class FailurePredictor:
    def __init__(self, model_path='model/predictive_maintenance_model.pkl', scaler_path='model/scaler.pkl'):
        # لود کردن مدل و اسکیلر ذخیره شده
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError("فایل‌های مدل یا اسکیلر یافت نشدند. ابتدا مدل را آموزش دهید.")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def predict(self, raw_data: dict) -> dict:
        """
        یک دیکشنری از داده‌های خام ورودی می‌گیرد و پیش‌بینی را انجام می‌دهد.
        ورودی نمونه:
        {
            'Type': 'L',
            'Air temperature [K]': 300.0,
            'Process temperature [K]': 310.0,
            'Rotational speed [rpm]': 1500,
            'Torque [Nm]': 40.0,
            'Tool wear [min]': 120
        }
        """
        # تبدیل دیکشنری ورودی به دیتافریم پانداس
        df_raw = pd.DataFrame([raw_data])

        # پیش‌پردازش و مهندسی ویژگی
        df_processed = engineer_features(df_raw)

        # مقیاس‌دهی (Scaling)
        features_scaled = self.scaler.transform(df_processed)

        # پیش‌بینی کد کلاس
        pred_code = int(self.model.predict(features_scaled)[0])

        # دریافت احتمالات برای هر کلاس (برای تحلیل دقیق‌تر)
        probabilities = self.model.predict_proba(features_scaled)[0]

        return {
            "prediction_code": pred_code,
            "failure_type": CLASS_MAPPING[pred_code],
            "confidence": round(float(probabilities[pred_code]) * 100, 2)
        }
