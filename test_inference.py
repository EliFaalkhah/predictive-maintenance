from src.predict import FailurePredictor

predictor = FailurePredictor()

# شبیه‌سازی داده ورودی یک سنسور
sample_sensor_data = {
    'Type': 'L',
    'Air temperature [K]': 298.1,
    'Process temperature [K]': 308.6,
    'Rotational speed [rpm]': 1410,
    'Torque [Nm]': 65.2,
    'Tool wear [min]': 5
}

result = predictor.predict(sample_sensor_data)
print(result)
