import yfinance as yf

# Download daily BTC-USD prices from Yahoo Finance
btc = yf.download('BTC-USD', start='2017-01-01', end='2025-10-08', interval='1h')

# Save to CSV
btc.to_csv('data/Bitcoin Historical Data.csv')
print("Downloaded BTC-USD data and saved to data/Bitcoin Historical Data.csv")