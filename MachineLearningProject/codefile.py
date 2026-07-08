# ============================================================
# MOBILE PHONE PRICE PREDICTION USING MACHINE LEARNING
# Feature Extraction using OneHotEncoder + Pipeline
# ============================================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import pickle

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("Processed_Flipdata.csv")

print("="*60)
print("ORIGINAL DATASET")
print("="*60)

print(df.head())

# ============================================================
# REMOVE UNNAMED COLUMN
# ============================================================

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

print("\nColumns")
print(df.columns)

# ============================================================
# DATA INFORMATION
# ============================================================

print("\nShape :", df.shape)

print(df.info())

print(df.describe())

# ============================================================
# DUPLICATES
# ============================================================

print("\nDuplicate Rows :", df.duplicated().sum())

df.drop_duplicates(inplace=True)

# ============================================================
# MISSING VALUES
# ============================================================

print(df.isnull().sum())

# ============================================================
# PRICE CLEANING
# ============================================================

df["Prize"] = (
    df["Prize"]
    .astype(str)
    .str.replace(",", "")
    .str.replace("₹", "")
)

df["Prize"] = pd.to_numeric(df["Prize"])

# ============================================================
# BATTERY CLEANING
# ============================================================

df["Battery_"] = (
    df["Battery_"]
    .astype(str)
    .str.extract("(\d+)")
)

df["Battery_"] = pd.to_numeric(df["Battery_"])

# ============================================================
# HEIGHT
# ============================================================

df["Mobile Height"] = pd.to_numeric(
    df["Mobile Height"],
    errors="coerce"
)

# ============================================================
# CAMERA CLEANING
# ============================================================

def extract_camera(value):

    value = str(value)

    value = value.replace("MP","")

    parts = value.split("+")

    total = 0

    for p in parts:

        p = p.strip()

        try:

            total += float(p)

        except:

            pass

    return total

df["Rear Camera"] = df["Rear Camera"].apply(extract_camera)

df["Front Camera"] = df["Front Camera"].apply(extract_camera)

# ============================================================
# FILL NUMERIC VALUES
# ============================================================

for col in df.select_dtypes(include=np.number).columns:

    df[col].fillna(df[col].median(), inplace=True)

# ============================================================
# FILL CATEGORICAL VALUES
# ============================================================

for col in df.select_dtypes(include="object").columns:

    df[col].fillna(df[col].mode()[0], inplace=True)

print("\nCleaned Dataset")

print(df.head())

# ============================================================
# HISTOGRAMS
# ============================================================

df.hist(figsize=(15,10))

plt.tight_layout()

plt.show()

# ============================================================
# BOXPLOTS
# ============================================================

for col in df.select_dtypes(include=np.number).columns:

    plt.figure(figsize=(6,3))

    sns.boxplot(x=df[col])

    plt.title(col)

    plt.show()

# ============================================================
# HEATMAP
# ============================================================

plt.figure(figsize=(10,8))

sns.heatmap(

    df.select_dtypes(include=np.number).corr(),

    annot=True,

    cmap="coolwarm"

)

plt.show()

# ============================================================
# FEATURES
# ============================================================

X = df.drop("Prize", axis=1)

y = df["Prize"]

print("\nTotal Features :", X.shape[1])

print(X.columns)
# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("=" * 60)
print("TRAINING SHAPE :", X_train.shape)
print("TESTING SHAPE  :", X_test.shape)

# ============================================================
# CATEGORICAL & NUMERICAL COLUMNS
# ============================================================

categorical_features = [
    "Model",
    "Colour",
    "Processor_"
]

numerical_features = [
    "Memory",
    "RAM",
    "Battery_",
    "Rear Camera",
    "Front Camera",
    "AI Lens",
    "Mobile Height"
]

# ============================================================
# PREPROCESSOR
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ============================================================
# LINEAR REGRESSION PIPELINE
# ============================================================

lr_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_r2 = r2_score(y_test, lr_pred)

print("\nLINEAR REGRESSION")
print("MAE :", lr_mae)
print("RMSE:", lr_rmse)
print("R2  :", lr_r2)

# ============================================================
# DECISION TREE PIPELINE
# ============================================================

dt_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeRegressor(
            random_state=42,
            max_depth=15
        ))
    ]
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_mae = mean_absolute_error(y_test, dt_pred)
dt_rmse = np.sqrt(mean_squared_error(y_test, dt_pred))
dt_r2 = r2_score(y_test, dt_pred)

print("\nDECISION TREE")
print("MAE :", dt_mae)
print("RMSE:", dt_rmse)
print("R2  :", dt_r2)

# ============================================================
# RANDOM FOREST PIPELINE
# ============================================================

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=300,
            random_state=42
        ))
    ]
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

print("\nRANDOM FOREST")
print("MAE :", rf_mae)
print("RMSE:", rf_rmse)
print("R2  :", rf_r2)

# ============================================================
# MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "MAE": [
        lr_mae,
        dt_mae,
        rf_mae
    ],
    "RMSE": [
        lr_rmse,
        dt_rmse,
        rf_rmse
    ],
    "R2 Score": [
        lr_r2,
        dt_r2,
        rf_r2
    ]
})

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(comparison)

best_model = comparison.loc[
    comparison["R2 Score"].idxmax()
]

print("\nBEST MODEL")
print(best_model)

# ============================================================
# FEATURE IMPORTANCE (Random Forest)
# ============================================================

# Get trained Random Forest model
rf = rf_model.named_steps["model"]

# Get feature names after preprocessing
feature_names = rf_model.named_steps["preprocessor"].get_feature_names_out()

# Create DataFrame
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n")
print("="*60)
print("TOP 20 IMPORTANT FEATURES")
print("="*60)

print(importance.head(20))

# ============================================================
# FEATURE IMPORTANCE GRAPH
# ============================================================

top20 = importance.head(20)

plt.figure(figsize=(10,8))

plt.barh(
    top20["Feature"],
    top20["Importance"]
)

plt.gca().invert_yaxis()

plt.title("Top 20 Feature Importance")

plt.xlabel("Importance")

plt.tight_layout()

plt.show()

# ============================================================
# ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(7,7))

plt.scatter(
    y_test,
    rf_pred
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted")

plt.show()

# ============================================================
# RESIDUAL PLOT
# ============================================================

residual = y_test - rf_pred

plt.figure(figsize=(7,5))

plt.scatter(
    rf_pred,
    residual
)

plt.axhline(
    y=0,
    color="red"
)

plt.xlabel("Predicted Price")

plt.ylabel("Residual")

plt.title("Residual Plot")

plt.show()

# ============================================================
# SAVE MODEL
# ============================================================

pickle.dump(
    rf_model,
    open("mobile_price_prediction_model.pkl","wb")
)

print("\nModel Saved Successfully.")

# ============================================================
# LOAD MODEL
# ============================================================

loaded_model = pickle.load(
    open("mobile_price_prediction_model.pkl","rb")
)

print("Model Loaded Successfully.")

# ============================================================
# PREDICT NEW MOBILE
# ============================================================

new_mobile = pd.DataFrame({

    "Model":["Infinix SMART 7"],

    "Colour":["Night Black"],

    "Memory":[128],

    "RAM":[8],

    "Battery_":[6000],

    "Rear Camera":[50],

    "Front Camera":[8],

    "AI Lens":[1],

    "Mobile Height":[16.76],

    "Processor_":["Unisoc Spreadtrum SC9863A1"]

})

prediction = loaded_model.predict(new_mobile)

print("\n")
print("="*60)
print("PREDICTED MOBILE PRICE")
print("="*60)

print("Estimated Price : ₹{:.2f}".format(prediction[0]))

# ============================================================
# FEATURE EXTRACTION RESULT
# ============================================================

print("\n")
print("="*60)
print("MOST IMPORTANT FEATURES")
print("="*60)

print(importance.head(10))

# ============================================================
# PROJECT COMPLETED
# ============================================================

print("\n")
print("="*60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*60)

plt.savefig("actual_vs_predicted.png", dpi=300)
plt.savefig("residual_plot.png", dpi=300)
plt.savefig("heatmap.png", dpi=300)
plt.savefig("histogram.png", dpi=300)