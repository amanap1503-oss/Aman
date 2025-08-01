import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv('/content/air_pollution_data.csv (1) (1).zip')
df.head()
df.info()
df.describe()
df.isnull().sum()
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['city'] = le.fit_transform(df['city'])
df.head()
df.drop(columns=['date'], inplace=True)
from sklearn.model_selection import train_test_split
x = df.drop(columns=['nh3'])
y = df['nh3']
x = df.drop(columns=["nh3"])
x
y = df['nh3']
y
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(xtrain, ytrain)
from sklearn.tree import DecisionTreeRegressor
model = DecisionTreeRegressor()
model.fit(xtrain, ytrain)

y_pred=model.predict(xtest)
r2_score(ytest, y_pred)
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(xtrain, ytrain)

y_pred=model.predict(xtest)
r2_score(ytest, y_pred)
