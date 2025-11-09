# Bangalore House Price Prediction

Machine learning model to predict house prices in Bangalore, India.

## Setup
1. Install requirements: `pip install -r requirements.txt`
2. Run the model: `python banglore_home_prices_final.py`

## Data
Uses Bangalore housing dataset with features:
- Location: Area/locality in Bangalore
- Size (BHK): Number of Bedrooms, Hall, Kitchen
- Total square footage: Total area in sq.ft
- Price: Price of the house in lakhs (INR)

## Model Details
- Algorithm: Linear Regression
- Accuracy: ~80% on test data
- Features used: Location, BHK, Square footage, Price per sq.ft

## Project Structure
```
bhphouse/
├── banglore_home_prices_final.py  # Main ML script
├── Bengaluru_House_Data.csv       # Dataset
├── columns.json                   # Model metadata
└── banglore_home_prices_model.pickle  # Trained model
```

## Usage
```python
from banglore_home_prices_final import predict_price

# Example prediction
location = "1st Phase JP Nagar"
sqft = 1000
bhk = 2
bath = 2

price = predict_price(location, sqft, bath, bhk)
print(f"Predicted price: {price} lakhs")
```

## Contributing
1. Fork the repository
2. Create a new branch
3. Make your changes
4. Submit a pull request

## License
MIT License