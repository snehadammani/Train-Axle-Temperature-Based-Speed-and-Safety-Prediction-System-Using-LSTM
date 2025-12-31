import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from keras.models import Model
from keras.layers import Input, LSTM, Dense
from keras.metrics import MeanAbsoluteError, Accuracy
from keras.callbacks import EarlyStopping
from keras.losses import MeanSquaredError
from joblib import dump

# Load data
df = pd.read_csv("tr18.csv")
df = df.dropna()
df = df[df['speed'] >= 0]

# Encode status (e.g., NORMAL = 0, WARNING = 1)
label_encoder = LabelEncoder()
df["status_encoded"] = label_encoder.fit_transform(df["status"])
dump(label_encoder, "label_encoder.save")

# Sanity check: ensure binary classification
unique_classes = df["status_encoded"].nunique()
if unique_classes != 2:
    raise ValueError(f"Expected 2 classes for status, but found {unique_classes}. Check your dataset.")

# Features & targets
features = df[["left_temp", "right_temp", "speed", "avg_temp", "temp_diff"]].values
status_target = df["status_encoded"].values  # binary 0 or 1
speed_target = df["speed"].values

# Feature scaling
scaler = MinMaxScaler()
features_scaled = scaler.fit_transform(features)
dump(scaler, "scaler.save")

# LSTM expects 3D input: (samples, time_steps, features)
X = features_scaled.reshape((features_scaled.shape[0], 1, features_scaled.shape[1]))
y_speed = speed_target
y_status = status_target  # binary

# Train-test split
X_train, X_test, y_speed_train, y_speed_test, y_status_train, y_status_test = train_test_split(
    X, y_speed, y_status, test_size=0.2, random_state=42
)

# Model definition
input_layer = Input(shape=(1, X.shape[2]))
lstm_out = LSTM(64, activation='tanh')(input_layer)

speed_out = Dense(1, name='speed_output')(lstm_out)
status_out = Dense(1, activation='sigmoid', name='status_output')(lstm_out)  # Binary output

model = Model(inputs=input_layer, outputs=[speed_out, status_out])

model.compile(
    optimizer='adam',
    loss={
        'speed_output': MeanSquaredError(),
        'status_output': 'binary_crossentropy'
    },
    metrics={
        'speed_output': MeanAbsoluteError(),
        'status_output': 'accuracy'
    }
)

# Training
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

model.fit(
    X_train,
    {'speed_output': y_speed_train, 'status_output': y_status_train},
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# Save model
model.save("lstm_axle_model.h5")
print(" Model trained and saved as 'lstm_axle_model.h5'")
