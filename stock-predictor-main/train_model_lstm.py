import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

# Load data
data = pd.read_csv('C:\\Users\\hitesh\\OneDrive\\Desktop\\zomato-train-model\\ZOMATO.CSV')

# Strip whitespace from column names
data.columns = data.columns.str.strip()

# Clean the 'close' column, ensuring it's numeric
data['close'] = pd.to_numeric(data['close'], errors='coerce')
data.dropna(subset=['close'], inplace=True)

# Resample data to 5-minute intervals
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data.set_index('Date', inplace=True)
data = data.resample('5T').agg({'close': 'mean'}).interpolate()

# Feature Engineering: Add technical indicators (Moving Averages and RSI)
# Moving averages (7-day and 21-day)
data['ma7'] = data['close'].rolling(window=7).mean()
data['ma21'] = data['close'].rolling(window=21).mean()

# RSI Calculation (Relative Strength Index)
delta = data['close'].diff(1)
gain = delta.where(delta > 0, 0)
loss = -delta.where(delta < 0, 0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
data['rsi'] = 100 - (100 / (1 + rs))

# Drop NaN values created by rolling calculations
data.dropna(inplace=True)

# Prepare the features (including 'close', 'ma7', 'ma21', and 'rsi')
features = ['close', 'ma7', 'ma21', 'rsi']
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data[features])

# Prepare the dataset for LSTM
def create_dataset(data, time_step=1):
    X, y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:(i + time_step), :])  # Use all features
        y.append(data[i + time_step, 0])  # Predict the 'close' price
    return np.array(X), np.array(y)

# Set time step
time_step = 5
X, y = create_dataset(scaled_data, time_step)
X = X.reshape(X.shape[0], X.shape[1], X.shape[2])

# Build the enhanced LSTM model with Bidirectional LSTM layers
model = Sequential()
model.add(Bidirectional(LSTM(100, return_sequences=True, input_shape=(X.shape[1], X.shape[2]))))
model.add(Dropout(0.3))
model.add(LSTM(100, return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(1))  # Output layer

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')


lr_scheduler = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, verbose=1)
early_stopping = EarlyStopping(monitor='loss', patience=10, verbose=1, restore_best_weights=True)
checkpoint = ModelCheckpoint('best_model.keras', monitor='loss', save_best_only=True, verbose=1)

# Train the model with the new structure and callbacks
model.fit(X, y, epochs=200, batch_size=32, callbacks=[lr_scheduler, early_stopping, checkpoint])


# Make predictions on the training data
train_predictions = model.predict(X)

# Inverse transform predictions to original scale
train_predictions = scaler.inverse_transform(np.concatenate((train_predictions, X[:, -1, 1:]), axis=1))[:, 0]
actual_values = scaler.inverse_transform(np.concatenate((y.reshape(-1, 1), X[:, -1, 1:]), axis=1))[:, 0]

# Calculate errors
errors = actual_values - train_predictions

# Create a DataFrame to store the results
results_df = pd.DataFrame({
    'Actual': actual_values.flatten(),
    'Predicted': train_predictions.flatten(),
    'Error': errors.flatten()
})

# Save results to CSV
results_df.to_csv('training_results.csv', index=False)
print("Training results saved as 'training_results.csv'")

# Save the model
model.save('lstm_stock_model.h5')
print("Model saved as 'lstm_stock_model.h5'")




