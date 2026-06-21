import pandas as pd

df = pd.read_csv("AirPassengers.csv")

print(df.head())
print(df.info())
print(df.isnull().sum())
df = df.dropna()
df['Month'] = pd.to_datetime(df['Month'])
df['Time'] = range(len(df))
X = df[['Time']]
y = df['Passengers']
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import mean_absolute_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("R2 Score:", r2)
future = pd.DataFrame({
    'Time': range(len(df), len(df)+12)
})

future_predictions = model.predict(future)

print(future_predictions)
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))

plt.plot(df['Time'], df['Passengers'],
         label='Historical Data')

plt.plot(future['Time'],
         future_predictions,
         color='red',
         label='Forecast')

plt.xlabel("Time")
plt.ylabel("Passengers")
plt.title("Passenger Forecast")

plt.legend()

plt.savefig("sales_forecast.png")
plt.show()