import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('/Users/abk/workspace/ML/eda/train.csv')

# We are working on Survived : wethear the passenger survived or not

# In the Univariate_analysis with categorical datatype
# we have two option countplot/barchar or PieChart

# Categorical Column
# Countplot
# sns.countplot(df['Survived'])
# df['Survived'].value_counts().plot(kind='bar')
# df['Pclass'].value_counts().plot(kind='bar')

# PiePlot
# df['Pclass'].value_counts().plot(kind='pie', autopct="%.2f")


# Numerical Data
# Histogram
# plt.hist(df['Age'], bins=5)
# plt.show()

# DistPlot
# sns.distplot(df['Age'])

# Box Plot
# sns.boxplot(df['Fare'])
sns.boxplot(df['Age'])
plt.show()