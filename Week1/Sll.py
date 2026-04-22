import pandas as pd

from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
df = pd.read_csv(r'Week1\placement.csv')

# print(df.head())

plt.scatter(df['cgpa'],df['package'])

x = df.iloc[:,0:1]
y = df.iloc[:,-1]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=2)

lr = LinearRegression()
lr.fit(x_train,y_train)
# print(x_test)
# print("--------------------")
# print(y_test)

print(lr.predict(x_test.iloc[0].values.reshape(1,1)))
