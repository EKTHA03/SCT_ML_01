import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import warnings

# Set random seed for reproducibility
np.random.seed(42)

def generate_synthetic_data(n_samples=500):
    """Generate synthetic housing data with realistic relationships."""
    if n_samples <= 0:
        raise ValueError("Number of samples must be positive")
    
    # Generate features with realistic ranges
    square_feet = np.random.uniform(1000, 5000, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.uniform(1, 4, n_samples)
    
    # Create price with realistic relationship to features
    # Add some noise to make it more realistic
    try:
        price = (
            200 * square_feet +  # $200 per sq ft
            25000 * bedrooms +   # $25k per bedroom
            35000 * bathrooms +  # $35k per bathroom
            np.random.normal(0, 50000, n_samples)  # Random noise
        )
        
        # Ensure no negative prices
        price = np.maximum(price, 0)
        
        # Create DataFrame
        data = pd.DataFrame({
            'square_feet': square_feet,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'price': price
        })
        
        return data
    except Exception as e:
        raise Exception(f"Error generating data: {str(e)}")

def main():
    try:
        # Suppress warnings
        warnings.filterwarnings('ignore')
        
        # Generate synthetic dataset
        print("Generating synthetic dataset...")
        df = generate_synthetic_data()
        
        # Check for missing values
        if df.isnull().any().any():
            print("Warning: Dataset contains missing values")
            df = df.dropna()
        
        print("\nFirst few rows of the dataset:")
        print(df.head())
        
        # Validate if we have enough data
        if len(df) < 10:
            raise ValueError("Not enough data points for meaningful analysis")
        
        # Separate features (X) and target variable (y)
        X = df[['square_feet', 'bedrooms', 'bathrooms']]
        y = df['price']
        
        # Split data into training and testing sets
        print("\nSplitting data into training and testing sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Create and train the model
        print("Training Linear Regression model...")
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Evaluate the model
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        
        print("\nModel Performance:")
        print(f"R² Score: {r2:.4f}")
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"Root Mean Squared Error: {np.sqrt(mse):.2f}")
        
        # Print feature coefficients
        print("\nFeature Coefficients:")
        for feature, coef in zip(X.columns, model.coef_):
            print(f"{feature}: ${coef:,.2f}")
        print(f"Intercept: ${model.intercept_:,.2f}")
        
        # Plotting
        try:
            # Visualize actual vs predicted prices
            plt.figure(figsize=(10, 6))
            plt.scatter(y_test, y_pred, alpha=0.5)
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            plt.xlabel("Actual Price ($)")
            plt.ylabel("Predicted Price ($)")
            plt.title("Actual vs Predicted House Prices")
            plt.tight_layout()
            
            # Visualize feature importance
            plt.figure(figsize=(8, 5))
            plt.bar(X.columns, model.coef_)
            plt.title("Feature Importance")
            plt.xlabel("Features")
            plt.ylabel("Coefficient Value ($)")
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            # Show plots
            plt.show()
            
        except Exception as e:
            print(f"Error in plotting: {str(e)}")
        
        # Example prediction with input validation
        example_house = np.array([[2500, 3, 2]])  # 2500 sq ft, 3 bed, 2 bath
        if example_house[0][0] < 0 or example_house[0][1] < 0 or example_house[0][2] < 0:
            raise ValueError("House features cannot be negative")
            
        predicted_price = model.predict(example_house)[0]
        print(f"\nExample Prediction:")
        print(f"House with 2500 sq ft, 3 bedrooms, 2 bathrooms")
        print(f"Predicted Price: ${predicted_price:,.2f}")

    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()