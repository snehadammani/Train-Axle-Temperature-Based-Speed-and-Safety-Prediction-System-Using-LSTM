# Train Axle Temperature-Based Speed and Safety Prediction System Using LSTM

## Project Overview

This project focuses on predicting train speed and axle safety status based on left and right axle temperature data using machine learning and deep learning techniques. The system is designed to enhance railway safety by identifying unsafe axle conditions such as overheating and abnormal temperature differentials, which are common causes of axle failure.

A hybrid modeling strategy is adopted in this work. XGBoost is used for real-time prediction and deployment due to its high accuracy and low inference latency, while a Long Short-Term Memory (LSTM) network is implemented for experimental deep-learning analysis and multi-output prediction.

---

## Objectives

* Monitor axle temperature conditions
* Detect unsafe axle behavior at an early stage
* Predict train speed and axle safety status
* Compare classical machine-learning models with deep-learning models
* Prepare the system for future time-series sensor data integration

---

## Dataset Description

The dataset contains sensor-based measurements related to train axle conditions.

### Dataset Columns

| Column Name | Description                                         |
| ----------- | --------------------------------------------------- |
| left_temp   | Left axle temperature (°C)                          |
| right_temp  | Right axle temperature (°C)                         |
| avg_temp    | Average axle temperature                            |
| temp_diff   | Absolute temperature difference between axles       |
| speed       | Train speed (km/h)                                  |
| status      | Axle safety condition (NORMAL / WARNING / CRITICAL) |

---

## Risk Classification Logic

| Status             | Axle Temperature (°C) | Differential Temperature (°C) | Risk Level |
| ------------------ | --------------------- | ----------------------------- | ---------- |
| Normal             | < 60                  | < 15                          | Safe       |
| Differential       | < 65                  | 15–19                         | Warning    |
| Hot Axle           | ≥ 65                  | < 20                          | Critical   |
| Hot + Differential | ≥ 65                  | ≥ 20                          | Extreme    |

---

## Exploratory Data Analysis

### Correlation Analysis

The correlation matrix highlights a strong relationship between left and right axle temperatures, while train speed shows very weak correlation with temperature features.

![Correlation Matrix](https://github.com/snehadammani/Train-Axle-Temperature-Based-Speed-and-Safety-Prediction-System-Using-LSTM/blob/main/correlation.png)

---

### Differential Axle Temperature Condition Zones

This visualization categorizes axle temperature differences into normal, warning, and critical zones.

![Differential Axle Temperature Zones](https://github.com/snehadammani/Train-Axle-Temperature-Based-Speed-and-Safety-Prediction-System-Using-LSTM/blob/main/Differential%20Axle%20Temperature%20Condition%20Zones.png)

---

### Axle Temperature vs Safety Status

Left Axle Temperature vs Status
![Left Axle Temperature vs Status](https://github.com/snehadammani/Train-Axle-Temperature-Based-Speed-and-Safety-Prediction-System-Using-LSTM/blob/main/Left%20Axle%20Temperature%20vs%20Status.png)

Right Axle Temperature vs Status
![Right Axle Temperature vs Status](https://github.com/snehadammani/Train-Axle-Temperature-Based-Speed-and-Safety-Prediction-System-Using-LSTM/blob/main/Right%20Axle%20Temperature%20vs%20Status.png)

---

### Left vs Right Axle Temperature Comparison

This plot compares temperature distributions of both axles against defined safety limits.

![Left vs Right Axle Temperature Comparison](https://github.com/snehadammani/Train-Axle-Temperature-Based-Speed-and-Safety-Prediction-System-Using-LSTM/blob/main/Left%20vs%20Right%20Axle%20Temperature%20Comparison.png)

---

## Model Performance Comparison

| Model                     | Accuracy (%) |
| ------------------------- | ------------ |
| Logistic Regression       | 99.50        |
| XGBoost Classifier        | 100.00       |
| Decision Tree Classifier  | 99.75        |
| Support Vector Classifier | 99.50        |
| LSTM                      | 57.14        |

The results indicate that XGBoost performs exceptionally well on tabular axle temperature data, making it suitable for real-time deployment. The LSTM model achieves lower accuracy due to the non-sequential nature of the current dataset.

---

## Justification for Using LSTM

LSTM is a type of recurrent neural network designed to model complex, non-linear relationships and temporal dependencies in data.

* The relationship between axle temperature, speed, and safety status is not strictly linear.
* LSTM provides a scalable architecture for future extension to time-series sensor data.
* The gated structure of LSTM improves robustness against noisy sensor readings.
* The model supports multi-output learning, enabling simultaneous prediction of speed (regression) and safety status (classification).

The use of LSTM in this project is primarily experimental and educational, demonstrating the application of deep learning in industrial safety monitoring systems.

---

## Model Usage Strategy

### XGBoost for Deployment

XGBoost is used in the Streamlit application due to its high accuracy, fast inference time, and suitability for real-time tabular data prediction.

### LSTM for Deep Learning Analysis

LSTM is used to demonstrate multi-output learning and to provide a foundation for future time-series–based safety prediction systems.

---

## Tools and Technologies

* Python
* Pandas, NumPy
* Scikit-learn
* XGBoost
* TensorFlow and Keras
* Matplotlib, Seaborn
* Streamlit

---

## Conclusion

This project demonstrates an effective and scalable approach to train axle safety monitoring using machine learning and deep learning techniques. By combining high-performance classical models with advanced neural networks, the system provides both real-time usability and future extensibility for time-series–based railway safety applications.
