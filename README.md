# 🚚 Amazon Delivery Time Prediction

## 📘 Project Overview
The **Amazon Delivery Time Prediction** project aims to accurately predict the delivery time for e-commerce orders using machine learning techniques. The model considers multiple influencing factors such as product type, traffic, weather, distance, and delivery agent characteristics to provide a reliable delivery time estimate.

This project was built using **Python**, **scikit-learn**, **Streamlit**, and **MLflow**, covering the complete lifecycle from data preprocessing to model deployment.

---

## 🎯 Objectives
- Predict delivery times for e-commerce orders.
- Improve delivery logistics and operational efficiency.
- Build an interactive web application for real-time delivery time predictions.
- Track and compare model performance using MLflow.

---

## 🧠 Skills & Technologies Used
- **Programming:** Python  
- **Machine Learning:** Regression Modeling (Linear Regression, Random Forest, Gradient Boosting)  
- **Data Processing:** Pandas, NumPy, Scikit-learn  
- **Visualization:** Matplotlib, Seaborn  
- **Experiment Tracking:** MLflow  
- **Web Application:** Streamlit  
- **Other Concepts:** Data Cleaning, Feature Engineering, Exploratory Data Analysis (EDA)

---

## 🏢 Domain
**E-Commerce and Logistics**

---

## 🧩 Problem Statement
Predict delivery times for e-commerce orders based on various factors such as:
- Product category and size  
- Distance between store and drop location  
- Traffic and weather conditions  
- Delivery agent details (age, rating, vehicle, etc.)  

The goal is to build a regression-based model that provides accurate time estimates to enhance delivery efficiency and customer satisfaction.

---

## 💼 Business Use Cases
- **Enhanced Delivery Logistics:** Optimize delivery schedules and reduce delays.  
- **Dynamic Adjustments:** Adjust delivery time predictions based on real-time traffic or weather.  
- **Agent Performance Analysis:** Evaluate agent performance and identify improvement areas.  
- **Operational Efficiency:** Enable better resource allocation and logistics planning.

---

## ⚙️ Project Workflow

### 1. Data Preparation
- Loaded and preprocessed the dataset (`amazon_delivery.csv`)
- Handled missing values and duplicates
- Standardized categorical features (traffic, weather, area type)

### 2. Exploratory Data Analysis (EDA)
- Analyzed trends in delivery times and agent performance
- Visualized correlations between features and target variables
- Generated insights using bar charts, scatter plots, and heatmaps

### 3. Feature Engineering
- Calculated geospatial distances using latitude and longitude
- Extracted time-based features such as hour of day and day of week
- Encoded categorical variables for model compatibility

### 4. Model Development
Trained and evaluated multiple regression models:
- Linear Regression  
- Random Forest Regressor  
- Gradient Boosting Regressor  

**Evaluation Metrics:**
- RMSE (Root Mean Squared Error)  
- MAE (Mean Absolute Error)  
- R² (Coefficient of Determination)

Tracked all models and metrics in **MLflow**.

### 5. Application Development
- Built a **Streamlit web app** that allows users to input order details (e.g., distance, traffic, weather, etc.)
- Displayed the predicted delivery time dynamically
- Integrated the trained model for real-time predictions

### 6. Model Tracking & Deployment
- Logged all models, hyperparameters, and metrics in MLflow
- Deployed the final model using Streamlit for accessibility

---

## 🧾 Dataset Description
**Filename:** `amazon_delivery.csv`

| Column Name | Description |
|--------------|-------------|
| `Order_ID` | Unique identifier for each order |
| `Agent_Age` | Age of the delivery agent |
| `Agent_Rating` | Rating of the agent |
| `Store_Latitude`, `Store_Longitude` | Store location |
| `Drop_Latitude`, `Drop_Longitude` | Customer delivery location |
| `Weather`, `Traffic`, `Vehicle`, `Area` | Delivery environment details |
| `Order_Date`, `Order_Time`, `Pickup_Time` | Timestamps for order lifecycle |
| `Category` | Type of product |
| `Delivery_Time` | Target variable (time taken in hours) |

---

## 🧰 Tools & Libraries
- **Python 3.x**
- **NumPy, Pandas, Matplotlib, Seaborn**
- **Scikit-learn, XGBoost**
- **MLflow**
- **Streamlit**

---

## 🧮 Results
- Built and evaluated multiple regression models.
- Achieved high accuracy (low RMSE and MAE) in predicting delivery times.
- Developed a fully functional Streamlit app for real-time predictions.
- Tracked all experiments and models via MLflow for transparency and comparison.

---

## 🌐 Application Demo
The **Streamlit App** allows users to:
- Input details like weather, distance, traffic, and agent rating  
- Instantly receive a predicted delivery time  
- Visualize performance comparisons between models  


---

## 📊 Project Evaluation Metrics

| Evaluation Area | Criteria |
|------------------|----------|
| **Data Preparation** | Clean and structured dataset |
| **Feature Engineering** | Distance, time-based, and encoded features |
| **Model Performance** | RMSE, MAE, R² |
| **Application Functionality** | Streamlit app usability |
| **Model Tracking** | MLflow logs and model comparisons |

---

## 🏁 Deliverables
- Cleaned and processed dataset  
- Python scripts for preprocessing, EDA, and modeling  
- Trained regression models  
- Streamlit web app for predictions  
- MLflow experiment tracking logs  
- Project documentation (`README.md`, code comments)

---

## ⏱️ Timeline (14 Days)
| Phase | Duration | Tasks |
|-------|-----------|-------|
| Day 1–3 | Data Cleaning & EDA | Data preprocessing and visualization |
| Day 4–6 | Feature Engineering | Distance and time-based features |
| Day 7–10 | Model Training | Regression models and evaluation |
| Day 11–12 | MLflow Integration | Model tracking and tuning |
| Day 13–14 | Deployment | Streamlit app and documentation |

---

## 🧑‍💻 Contributors
**Project Team:**  
- Mungade Omkar — Data Scientist / Developer  
- [Labmentix]  

---

## 🏷️ Technical Tags
`Python` · `Machine Learning` · `Regression` · `EDA` · `Streamlit` · `MLflow` · `E-Commerce` · `Data Science`

---

## 📜 License
This project is developed for educational and research purposes.  
© 2025 Mungade Omkar. All rights reserved.

---

## ✅ Conclusion
The **Amazon Delivery Time Prediction** system provides a reliable, data-driven approach to forecasting delivery durations, enhancing both customer experience and operational logistics for e-commerce platforms.


