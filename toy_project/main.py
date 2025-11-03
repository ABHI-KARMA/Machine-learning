import numpy as np
import pandas as pd

df = pd.read_csv('/Users/abk/workspace/ML/toy_project/placement.csv')

print(df.shape)

# Steps
# 0. Preprocess + EDA + Feature Selection
# 1. Extract input and output cols
# 2. Scale the values
# 3. Train test split
# 4. Train the model
# 5. Evaluate the model/model selection
# 6. Deploy the model

# Preprocessing
df = df.iloc[:,1:]

# EDA
import matplotlib.pyplot as plt
plt.scatter(df['cgpa'], df['iq'], c=df['placement'])
# plt.show()

# Extract input and output columns
X = df.iloc[:,0:2]
Y = df.iloc[:,-1]

# Train Test Split
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X, Y, test_size=0.1)

# Scale the values
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train the model
from sklearn.linear_model import LogisticRegression
clf = LogisticRegression()
clf.fit(X_train, Y_train)

# Evaluate the model/model selection
y_prediction = clf.predict(X_test)
from sklearn.metrics import accuracy_score
print(accuracy_score(Y_test, y_prediction))

