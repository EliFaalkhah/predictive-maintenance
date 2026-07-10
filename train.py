# train.py
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from src.preprocess import engineer_features

# ایجاد پوشه مدل در صورت عدم وجود
os.makedirs('model', exist_ok=True)

print("--- Step 1: Loading Data ---")
df = pd.read_csv('ai4i2020.csv')

# تبدیل کلاس‌ها و حذف کلاس RNF
df['Machine failure'] = 0
df.loc[df['TWF'] == 1, 'Machine failure'] = 1
df.loc[df['HDF'] == 1, 'Machine failure'] = 2
df.loc[df['PWF'] == 1, 'Machine failure'] = 3
df.loc[df['OSF'] == 1, 'Machine failure'] = 4
df.loc[df['RNF'] == 1, 'Machine failure'] = 5

df_final = df[df['Machine failure'] != 5].copy()
df_final.drop(['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'], axis=1, inplace=True)

# جداسازی ویژگی‌ها و هدف
X_raw = df_final.drop('Machine failure', axis=1)
y = df_final['Machine failure']

print("--- Step 2: Feature Engineering ---")
X_engineered = engineer_features(X_raw)

# تقسیم داده‌ها
X_train, X_test, y_train, y_test = train_test_split(X_engineered, y, test_size=0.2, random_state=0, stratify=y)

print("--- Step 3: Balancing Data with SMOTE ---")
smote = SMOTE(random_state=0)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("--- Step 4: Scaling ---")
sc = MinMaxScaler()
X_train_res = sc.fit_transform(X_train_res)
X_test_scaled = sc.transform(X_test)

print("--- Step 5: Training Model ---")
rf_model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0, bootstrap=True)
rf_model.fit(X_train_res, y_train_res)

# ذخیره مدل و اسکیلر
joblib.dump(rf_model, 'model/predictive_maintenance_model.pkl')
joblib.dump(sc, 'model/scaler.pkl')
print("Model and Scaler successfully saved in 'model/' directory!")
