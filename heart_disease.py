# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report

# Load dataset
disease_df = pd.read_csv("framingham.csv")

# Remove unnecessary column
disease_df.drop(columns=['education'], inplace=True)

# Rename column
disease_df.rename(columns={'male': 'Sex_male'}, inplace=True)

# Remove missing values
disease_df.dropna(axis=0, inplace=True)

# Display first 5 rows
print(disease_df.head())

# Features and target
X = np.asarray(disease_df[['age', 'Sex_male',
                           'cigsPerDay', 'totChol',
                           'sysBP', 'glucose']])

y = np.asarray(disease_df['TenYearCHD'])

# Standardize data
X = preprocessing.StandardScaler().fit(X).transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=4)

print("Train set:", X_train.shape, y_train.shape)
print("Test set:", X_test.shape, y_test.shape)

# Create model
logreg = LogisticRegression()

# Train model
logreg.fit(X_train, y_train)

# Prediction
y_pred = logreg.predict(X_test)

# Accuracy
print("Accuracy of model =", accuracy_score(y_test, y_pred))

# Classification report
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

conf_matrix = pd.DataFrame(
    data=cm,
    columns=['Predicted:0', 'Predicted:1'],
    index=['Actual:0', 'Actual:1']
)

# Plot confusion matrix
plt.figure(figsize=(8,5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap="Greens")

plt.title("Confusion Matrix")
plt.show()