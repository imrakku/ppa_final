import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from io import StringIO

# --- Configuration ---
CUSTOMER_INPUT_FILE = "cleaned_customer_data_customer_level.csv"
ORDER_INPUT_FILE = "cleaned_customer_data_order_level.csv"
OUTPUT_REPORT = "eda_summary_report.txt"

def perform_eda():
    """Performs comprehensive EDA on the cleaned customer and order data."""
    
    print("--- Starting Exploratory Data Analysis (EDA) ---")
    
    try:
        customer_df = pd.read_csv(CUSTOMER_INPUT_FILE)
        order_df = pd.read_csv(ORDER_INPUT_FILE)
    except FileNotFoundError:
        print(f"Error: Cleaned data files not found. Please ensure data_cleaning.py was run successfully.")
        return

    # Convert 'age' to numeric for proper analysis
    customer_df['age'] = pd.to_numeric(customer_df['age'], errors='coerce').fillna(customer_df['age'].median())
    
    # Convert date columns back to datetime objects for time-series analysis
    order_df['order_date'] = pd.to_datetime(order_df['order_date'])
    
    # --- EDA Report Generation ---
    report = StringIO()
    
    report.write("==================================================\n")
    report.write("          EXPLORATORY DATA ANALYSIS REPORT\n")
    report.write("==================================================\n\n")
    
    # 1. Descriptive Statistics
    report.write("1. DESCRIPTIVE STATISTICS (Customer-Level Data)\n")
    report.write("--------------------------------------------------\n")
    report.write(customer_df[['total_spent', 'order_frequency', 'loyalty_points', 'days_since_last_order', 'customer_tenure_days']].describe().to_string())
    report.write("\n\n")
    
    report.write("2. CATEGORICAL VARIABLE COUNTS (Customer-Level Data)\n")
    report.write("--------------------------------------------------\n")
    for col in ['churned', 'gender', 'city']:
        report.write(f"\n--- {col.upper()} DISTRIBUTION ---\n")
        report.write(customer_df[col].value_counts().to_string())
    report.write("\n\n")

    # 3. Order Analysis (Order-Level Data)
    report.write("3. ORDER-LEVEL ANALYSIS\n")
    report.write("--------------------------------------------------\n")
    
    report.write("\n--- TOP 10 RESTAURANTS ---\n")
    report.write(order_df['restaurant_name'].value_counts().nlargest(10).to_string())
    
    report.write("\n--- TOP 10 DISH CATEGORIES ---\n")
    report.write(order_df['category'].value_counts().nlargest(10).to_string())
    
    report.write("\n--- DELIVERY STATUS DISTRIBUTION ---\n")
    report.write(order_df['delivery_status'].value_counts().to_string())
    
    report.write("\n--- PAYMENT METHOD DISTRIBUTION ---\n")
    report.write(order_df['payment_method'].value_counts().to_string())
    report.write("\n\n")
    
    # 4. Correlation Analysis (Numerical Features)
    report.write("4. CORRELATION MATRIX (Customer-Level Numerical Features)\n")
    report.write("--------------------------------------------------\n")
    corr_matrix = customer_df[['total_spent', 'order_frequency', 'loyalty_points', 'days_since_last_order', 'customer_tenure_days', 'age']].corr()
    report.write(corr_matrix.to_string())
    report.write("\n\n")
    
    # --- Visualization Generation ---
    
    # Set up plotting style
    sns.set_style("whitegrid")
    
    # 1. Distribution of Total Spent
    plt.figure(figsize=(10, 6))
    sns.histplot(customer_df['total_spent'], bins=30, kde=True, color='skyblue')
    plt.title('Distribution of Total Spent by Customer')
    plt.xlabel('Total Spent (Monetary Value)')
    plt.ylabel('Number of Customers')
    plt.savefig('eda_total_spent_distribution.png')
    plt.close()
    
    # 2. Churn Rate by City
    plt.figure(figsize=(12, 6))
    churn_by_city = customer_df.groupby('city')['churned'].value_counts(normalize=True).mul(100).unstack().fillna(0)
    churn_by_city.plot(kind='bar', stacked=True, colormap='viridis')
    plt.title('Churn Rate by City')
    plt.ylabel('Percentage')
    plt.xlabel('City')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Churned Status')
    plt.tight_layout()
    plt.savefig('eda_churn_by_city.png')
    plt.close()
    
    # 3. Order Volume by Day of Week
    order_df['day_of_week'] = order_df['order_date'].dt.day_name()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    plt.figure(figsize=(10, 6))
    sns.countplot(x='day_of_week', data=order_df, order=day_order, palette='magma')
    plt.title('Order Volume by Day of Week')
    plt.xlabel('Day of Week')
    plt.ylabel('Total Orders')
    plt.tight_layout()
    plt.savefig('eda_orders_by_day.png')
    plt.close()
    
    # 4. Delivery Delay Rate by Restaurant (Top 10)
    delay_rate = order_df.groupby('restaurant_name')['delivery_delay'].mean().nlargest(10).sort_values(ascending=False)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x=delay_rate.index, y=delay_rate.values, palette='Reds_d')
    plt.title('Top 10 Restaurants by Delivery Delay Rate')
    plt.xlabel('Restaurant Name')
    plt.ylabel('Delay Rate (Proportion of Orders)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('eda_delay_by_restaurant.png')
    plt.close()
    
    # Save the report
    with open(OUTPUT_REPORT, 'w') as f:
        f.write(report.getvalue())
        
    print(f"EDA Summary Report saved to {OUTPUT_REPORT}")
    print("Visualizations saved as PNG files.")
    print("--- EDA Complete ---")

if __name__ == "__main__":
    perform_eda()
