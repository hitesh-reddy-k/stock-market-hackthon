
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

data = pd.read_csv('C:\\Users\\hitesh\\OneDrive\\Desktop\\zomato-train-model\\ZOMATO.CSV')

data.columns = data.columns.str.strip()

data['close'] = pd.to_numeric(data['close'], errors='coerce')
data.dropna(subset=['close'], inplace=True)

data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data.set_index('Date', inplace=True)
data = data.resample('min').agg({'close': 'mean'}).interpolate()  

data['ma7'] = data['close'].rolling(window=7).mean()
data['ma21'] = data['close'].rolling(window=21).mean()

delta = data['close'].diff(1)
gain = delta.where(delta > 0, 0)
loss = -delta.where(delta < 0, 0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
data['rsi'] = 100 - (100 / (1 + rs))

data.dropna(inplace=True)

features = ['close', 'ma7', 'ma21', 'rsi']
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data[features])

def create_dataset(data, time_step=1):
    X, y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:(i + time_step), :]) 
        y.append(data[i + time_step, 0])
    return np.array(X), np.array(y)

time_step = 5
X, y = create_dataset(scaled_data, time_step)
X = X.reshape(X.shape[0], X.shape[1], X.shape[2])

model = Sequential()
model.add(Bidirectional(LSTM(100, return_sequences=True, input_shape=(X.shape[1], X.shape[2]))))
model.add(Dropout(0.3))
model.add(LSTM(100, return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

lr_scheduler = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, verbose=1)
early_stopping = EarlyStopping(monitor='loss', patience=10, verbose=1, restore_best_weights=True)
checkpoint = ModelCheckpoint('best_model.keras', monitor='loss', save_best_only=True, verbose=1)

model.fit(X, y, epochs=200, batch_size=32, callbacks=[lr_scheduler, early_stopping, checkpoint])

def predict_next_intervals(model, last_data, num_predictions):
    predictions = []
    for _ in range(num_predictions):
        pred = model.predict(last_data.reshape(1, last_data.shape[0], last_data.shape[1]))
        predictions.append(pred[0, 0])  

        last_data = np.append(last_data[1:], [[pred[0, 0], last_data[-1, 1], last_data[-1, 2], last_data[-1, 3]]], axis=0)
    return np.array(predictions)

num_predictions = 78  
last_data = scaled_data[-time_step:] 
predictions = predict_next_intervals(model, last_data, num_predictions)

predictions = scaler.inverse_transform(np.concatenate((predictions.reshape(-1, 1), last_data[-1, 1:].reshape(1, -1)), axis=1))[:, 0]

predicted_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(minutes=5), periods=num_predictions, freq='5T')
predictions_df = pd.DataFrame({'Date': predicted_dates, 'Predicted Close': predictions})

predictions_df.to_csv('predicted_stock_prices.csv', index=False)
print("Predicted stock prices saved to 'predicted_stock_prices.csv'.")

plt.figure(figsize=(14, 7))
plt.plot(data['close'], label='Historical Close Prices', color='blue')
plt.plot(predictions_df['Date'], predictions_df['Predicted Close'], label='Predicted Close Prices', color='red')
plt.title('Predicted Stock Prices for Next Trading Day')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('predicted_stock_prices_plot.png')
plt.show()
