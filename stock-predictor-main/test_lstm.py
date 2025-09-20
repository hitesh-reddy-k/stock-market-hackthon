import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import matplotlib.pyplot as plt


model = load_model('lstm_stock_model.h5')


data = pd.read_csv('C:\\Users\\hitesh\\OneDrive\\Desktop\\zomato-train-model\\ZOMATO2.CSV')


data.columns = data.columns.str.strip()


data['close'] = pd.to_numeric(data['close'], errors='coerce')
data.dropna(subset=['close'], inplace=True)

# Resample data to 5-minute intervals
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data.set_index('Date', inplace=True)
data = data.resample('5T').agg({'close': 'mean'}).interpolate()

# Scale the data (fit the scaler on the entire data)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data['close'].values.reshape(-1, 1))

# Prepare the dataset for LSTM prediction
def create_test_dataset(data, time_step=1):
    X = []
    for i in range(len(data) - time_step):
        X.append(data[i:(i + time_step), 0])
    return np.array(X)

# Set time step 
time_step = 5
X_test = create_test_dataset(scaled_data, time_step)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Use the last sequence of the current dataset for predictions
last_sequence = scaled_data[-time_step:].reshape(1, time_step, 1)

# Number of 5-minute intervals in the next day 
n_intervals = 78
predictions = []

for i in range(n_intervals):
    next_pred = model.predict(last_sequence)
    
    next_pred = next_pred.reshape(1, 1, 1)
    
    predictions.append(next_pred[0, 0, 0])
    
    last_sequence = np.append(last_sequence[:, 1:, :], next_pred, axis=1)

predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

next_day_start = pd.Timestamp('09:15:00')
time_range = pd.date_range(start=next_day_start, periods=n_intervals, freq='5T')

predicted_df = pd.DataFrame({'Time': time_range, 'Predicted': predictions.flatten()})

predicted_df.to_csv('next_day_prediction_results.csv', index=False)
print("Next day's prediction results saved as 'next_day_prediction_results.csv'")

plt.figure(figsize=(14, 7))
plt.plot(predicted_df['Time'], predicted_df['Predicted'], label='Predicted Prices for the Next Day', color='green')
plt.title('Predicted Prices for the Next Day (5-minute intervals)')
plt.xlabel('Time')
plt.ylabel('Stock Price')
plt.xticks(rotation=45)
plt.legend()
plt.grid()
plt.show()
