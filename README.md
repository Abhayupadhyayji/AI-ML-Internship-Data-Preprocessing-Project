# AI-ML-Internship-Data-Preprocessing-Project
This project demonstrates fundamental data preprocessing steps required before training AI/ML models.   It covers handling missing values, encoding categorical features, normalization, and outlier detection/removal.
AI-ML-Internship/
│
├── README.md
├── data/
│   └── dataset.csv
│
├── notebooks/
│   └── data_preprocessing.ipynb
│
├── scripts/
│   └── preprocess.py
│
└── requirements.txt

# 🧠 AI & ML Internship — Data Preprocessing Project

## 📋 Objective
This project demonstrates fundamental data preprocessing steps required before training AI/ML models.  
It covers handling missing values, encoding categorical features, normalization, and outlier detection/removal.

---

## 🚀 Steps Performed

1. **Import Dataset**
   - Load the dataset using pandas.
   - Explore dataset info (shape, dtypes, null values).

2. **Handle Missing Values**
   - Fill missing numerical values using mean/median.
   - Impute categorical values using mode.

3. **Encode Categorical Features**
   - Convert non-numeric columns using Label Encoding or One-Hot Encoding.

4. **Normalize / Standardize**
   - Use `StandardScaler` or `MinMaxScaler` from sklearn.

5. **Outlier Detection**
   - Visualize outliers using Boxplots.
   - Remove them using IQR method.

---

## 🧩 Libraries Used
- pandas  
- numpy  
- matplotlib  
- seaborn  
- scikit-learn  

---

## 📊 Example Output
- Cleaned dataset ready for training.
- Boxplots before and after outlier removal.
- Summary report of preprocessing.

---

## 🧰 How to Run
```bash
pip install -r requirements.txt
python scripts/preprocess.py

---

### 🧾 `scripts/preprocess.py` (example code)
```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv("data/dataset.csv")
print("Initial Data Info:")
print(df.info())
print(df.isnull().sum())

# 2. Handle missing values
df.fillna(df.mean(numeric_only=True), inplace=True)
for col in df.select_dtypes(include='object'):
    df[col].fillna(df[col].mode()[0], inplace=True)

# 3. Encode categorical features
encoder = LabelEncoder()
for col in df.select_dtypes(include='object'):
    df[col] = encoder.fit_transform(df[col])

# 4. Normalize numerical features
scaler = StandardScaler()
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = scaler.fit_transform(df[num_cols])

# 5. Visualize and remove outliers
for col in num_cols:
    sns.boxplot(df[col])
    plt.title(f"Boxplot for {col}")
    plt.show()

Q1 = df[num_cols].quantile(0.25)
Q3 = df[num_cols].quantile(0.75)
IQR = Q3 - Q1
df = df[~((df[num_cols] < (Q1 - 1.5 * IQR)) | (df[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1)]

print("\nCleaned Dataset Shape:", df.shape)
df.to_csv("data/cleaned_dataset.csv", index=False)
