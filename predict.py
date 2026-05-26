# ==============================
# Real-Time IDS Prediction Demo
# ==============================

import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder

# ==============================
# Dataset Column Names
# ==============================

columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
    'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised',
    'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files',
    'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

# ==============================
# Load Model + Feature Names
# ==============================

model = joblib.load('models/ids_model.pkl')

feature_names = joblib.load(
    'models/feature_names.pkl'
)

print("\n🚀 IDS Prediction System Started")

# ==============================
# Load Dataset
# ==============================

data = pd.read_csv(
    'dataset/KDDTest+.txt',
    names=columns
)

# ==============================
# Convert Labels
# ==============================

data['label'] = data['label'].apply(
    lambda x: 'normal' if x == 'normal' else 'attack'
)

# ==============================
# Remove Weak Features
# ==============================

drop_columns = [
    'num_outbound_cmds',
    'is_host_login'
]

data.drop(
    drop_columns,
    axis=1,
    inplace=True
)

# ==============================
# One-Hot Encoding
# ==============================

data = pd.get_dummies(
    data,
    columns=['protocol_type', 'service', 'flag']
)

# ==============================
# Match Training Features
# ==============================

for col in feature_names:
    if col not in data.columns:
        data[col] = 0

# Keep same feature order
data = data.reindex(
    columns=feature_names + ['label', 'difficulty'],
    fill_value=0
)

# ==============================
# Encode Labels
# ==============================

label_encoder = LabelEncoder()

data['label'] = label_encoder.fit_transform(
    data['label']
)

# ==============================
# Features and Labels
# ==============================

X = data.drop(
    ['label', 'difficulty'],
    axis=1
)

y = data['label']

# ==============================
# Normal Traffic Test
# ==============================

normal_sample = X[y == 0].iloc[0].values.reshape(1, -1)

print("\n🔹 Testing Normal Traffic...")

normal_prediction = model.predict(normal_sample)

if normal_prediction[0] == 1:
    print("⚠️ Attack Detected")
else:
    print("✅ Normal Network Traffic")

# ==============================
# Attack Traffic Test
# ==============================

attack_sample = X[y == 1].iloc[0].values.reshape(1, -1)

print("\n🔹 Testing Suspicious Traffic...")

attack_prediction = model.predict(attack_sample)

if attack_prediction[0] == 1:
    print("⚠️ ALERT: Attack Detected")
else:
    print("✅ Normal Network Traffic")