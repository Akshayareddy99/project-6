import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

#Load your file
df=pd.read_csv("Train.csv")

#Prepare data for project
df['ds']=pd.to_datetime(df['order_date'])
df['y']=df['units_sold']

df=df[['ds','y']]

#Initialiize and fit your model
model=Prophet()
model.fit(df)

#Forecast for next 30 days
future=model.make_future_dataframe(periods=30)
forecast=model.predict(future)

#plot the forecast
model.plot(forecast)
plt.title("Sales Forecast")
plt.show()

#Optional:plot components(trend,weekly pattern)
model.plot_components(forecast)
plt.show()