import numpy as np
from keras.models import load_model
from joblib import load

# Load saved assets
model = load_model("lstm_axle_model.h5")
scaler = load("scaler.save")
label_encoder = load("label_encoder.save")

# Input
left_temp = 30.93
right_temp = 35.97
speed = 30.47

avg_temp = (left_temp + right_temp) / 2
temp_diff = abs(left_temp - right_temp)

new_data = np.array([[left_temp, right_temp, speed, avg_temp, temp_diff]])

# Transform
new_data_scaled = scaler.transform(new_data)
new_data_reshaped = new_data_scaled.reshape((1, 1, 5))

# Predict
predicted_speed, predicted_status = model.predict(new_data_reshaped)
predicted_label = label_encoder.inverse_transform([np.argmax(predicted_status)])

# Output
print(f"Input: Left = {left_temp}°C, Right = {right_temp}°C, Speed = {speed} km/h")
print(f"Predicted Speed: {predicted_speed[0][0]*100:.2f} km/h")
#print(f"Predicted Status: {predicted_label[0]}")
