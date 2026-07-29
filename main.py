import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Display all columns
pd.set_option('display.max_columns', None)


# ==========================================================
# Load Dataset
# ==========================================================

df = pd.read_csv(
    "../data/DataCoSupplyChainDataset.csv",
    encoding="latin1"
)


# ==========================================================
# DATA UNDERSTANDING
# ==========================================================

print("\n========= FIRST 5 ROWS =============")
print(df.head())

print("\n======= DATASET SHAPE ===============")
print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])


print("\n======= COLUMN NAMES ===========")
print(df.columns)


print("\n========== DATASET INFORMATION ==========")
df.info()


print("\n========== DATA TYPES ==========")
print(df.dtypes)


print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\nTotal Missing Values :",
      df.isnull().sum().sum())


print("\n========== DUPLICATE RECORDS ==========")
print("Total Duplicate Rows :",
      df.duplicated().sum())


print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))



# ==========================================================
# DATA CLEANING
# ==========================================================


print("\n========== BEFORE CLEANING MISSING VALUES ==========")
print(df.isnull().sum())


# Remove columns with excessive missing values

df.drop(
    columns=['Product Description'],
    inplace=True
)


df.drop(
    columns=['Order Zipcode'],
    inplace=True
)


# Handle remaining missing values
# NOTE: Customer Lname is dropped later with the other PII columns,
# so no need to fillna it here anymore.

df['Customer Zipcode'] = df['Customer Zipcode'].fillna(
    df['Customer Zipcode'].median()
)



print("\n========== AFTER CLEANING MISSING VALUES ==========")

print(df.isnull().sum())

print("\nTotal Missing Values :",
      df.isnull().sum().sum())



# Remove duplicates

print("\n========== DUPLICATE RECORDS ==========")

print("Total Duplicate Rows :",
      df.duplicated().sum())


df.drop_duplicates(
    inplace=True
)


print("\n========== AFTER REMOVING DUPLICATES ==========")

print("Duplicate Rows :",
      df.duplicated().sum())



# Convert date columns to datetime format

df['order date (DateOrders)'] = pd.to_datetime(
    df['order date (DateOrders)']
)


df['shipping date (DateOrders)'] = pd.to_datetime(
    df['shipping date (DateOrders)']
)



print("\n========== DATE COLUMNS ==========")

print(
    df[
        [
            'order date (DateOrders)',
            'shipping date (DateOrders)'
        ]
    ].dtypes
)



# Remove columns that are not required for analysis
df.drop(
    columns=[
        'Customer Email',
        'Customer Password',
        'Customer Street',
        'Customer Fname',
        'Customer Lname',
        'Product Image'
    ],
    inplace=True
)



# ==========================================================
# OUTLIER TREATMENT (IQR Method)
# ==========================================================
# Requirement: identify AND neutralize outliers, not just detect them.
# Using IQR capping (winsorization) instead of dropping rows,
# so we don't lose data volume.

def cap_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    data[column] = np.clip(data[column], lower_bound, upper_bound)
    return data


outlier_cols = [
    "Sales",
    "Order Profit Per Order",
    "Order Item Quantity",
    "Benefit per order",
    "Product Price"
]

print("\n========== BEFORE OUTLIER TREATMENT ==========")
print(df[outlier_cols].describe())

for col in outlier_cols:
    df = cap_outliers_iqr(df, col)

print("\n========== AFTER OUTLIER TREATMENT ==========")
print(df[outlier_cols].describe())



# Final cleaned dataset

print("\n========== FINAL DATASET ==========")

print("Rows :", df.shape[0])
print("Columns :", df.shape[1])

print("\nFinal Missing Values Check :", df.isnull().sum().sum())



# Save cleaned dataset for further analysis

df.to_csv(
    "../data/Cleaned_SupplyChainDataset.csv",
    index=False
)


print("\n========== CLEAN DATA SAVED ==========")



# ==========================================================
# EDA
# ==========================================================


# ==========================================================
# 1. Delivery Status Analysis
# ==========================================================


print("\n========== DELIVERY STATUS COUNT ==========")

print(
    df["Delivery Status"].value_counts()
)


plt.figure(figsize=(8,5))

df["Delivery Status"].value_counts().plot(
    kind="bar",
    color="steelblue"
)

plt.title("Delivery Status Distribution")
plt.xlabel("Delivery Status")
plt.ylabel("Number of Orders")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()



# ==========================================================
# 2. Shipping Mode Analysis
# ==========================================================


print("\n========== SHIPPING MODE COUNT ==========")

print(
    df["Shipping Mode"].value_counts()
)


plt.figure(figsize=(8,5))

df["Shipping Mode"].value_counts().plot(
    kind="bar",
    color="orange"
)

plt.title("Shipping Mode Distribution")
plt.xlabel("Shipping Mode")
plt.ylabel("Number of Orders")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()



# ==========================================================
# 3. Sales Analysis
# ==========================================================


print("\n========== SALES SUMMARY ==========")

print(
    df["Sales"].describe()
)


plt.figure(figsize=(8,5))

plt.hist(
    df["Sales"],
    bins=30,
    edgecolor="black",
)


plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.show()



# ==========================================================
# 4. Category Sales Analysis
# ==========================================================


print("\n========== CATEGORY SALES ==========")


category_sales = df.groupby(
    "Category Name"
)["Sales"].sum().sort_values(
    ascending=False
).head(10)


print(category_sales)



plt.figure(figsize=(10,7))


category_sales.plot(
    kind="barh",
    color="skyblue"
)


plt.title("top 10 Categories by Sales ")
plt.xlabel("Total Sales")
plt.ylabel("Category")
plt.tight_layout()
plt.show()



# ==========================================================
# 5. Profit Analysis
# ==========================================================

print("\n========== PROFIT SUMMARY ==========")

print(
    df["Order Profit Per Order"].describe()
)

plt.figure(figsize=(8,5))

plt.hist(
    df["Order Profit Per Order"],
    bins=30,
    color="green",
    edgecolor="black"
)

plt.title("Profit Distribution")
plt.xlabel("Profit Per Order")
plt.ylabel("Number of Orders")

plt.tight_layout()

plt.savefig(
    "../images/profit_distribution_eda.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# 6. Customer Segment Analysis
# ==========================================================

print("\n========== CUSTOMER SEGMENT COUNT ==========")

print(
    df["Customer Segment"].value_counts()
)

plt.figure(figsize=(8,5))

df["Customer Segment"].value_counts().plot(
    kind="bar",
    color="purple"
)

plt.title("Customer Segment Distribution")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Orders")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "../images/customer_segment_distribution_eda.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================================
# 7. Market Analysis
# ==========================================================

print("\n========== MARKET COUNT ==========")

print(
    df["Market"].value_counts()
)

plt.figure(figsize=(10,6))

df["Market"].value_counts().plot(
    kind="bar",
    color="teal"
)

plt.title("Orders by Market")
plt.xlabel("Market")
plt.ylabel("Number of Orders")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "../images/market_distribution_eda.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# 8. Region Analysis
# ==========================================================

print("\n========== REGION COUNT ==========")

print(df["Order Region"].value_counts())

plt.figure(figsize=(12,6))

df["Order Region"].value_counts().head(10).plot(
    kind="bar",
    color="darkcyan"
)

plt.title("Top 10 Order Regions")
plt.xlabel("Order Region")
plt.ylabel("Number of Orders")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "../images/order_region_eda.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# 9. Order Status Analysis
# ==========================================================

print("\n========== ORDER STATUS COUNT ==========")

print(df["Order Status"].value_counts())

plt.figure(figsize=(10,5))

df["Order Status"].value_counts().plot(
    kind="bar",
    color="tomato"
)

plt.title("Order Status Distribution")
plt.xlabel("Order Status")
plt.ylabel("Number of Orders")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "../images/order_status_eda.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# 10. Late Delivery Risk Analysis
# ==========================================================

print("\n========== LATE DELIVERY RISK ==========")

print(df["Late_delivery_risk"].value_counts())

plt.figure(figsize=(6,5))

df["Late_delivery_risk"].value_counts().plot(
    kind="bar",
    color="red"
)

plt.title("Late Delivery Risk")
plt.xlabel("Risk")
plt.ylabel("Number of Orders")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "../images/late_delivery_risk_eda.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# 11. Monthly Sales Trend
# ==========================================================

df["Order Month"] = df["order date (DateOrders)"].dt.month
df["Order Month Name"] = df["order date (DateOrders)"].dt.month_name()

monthly_sales = (
    df.groupby(["Order Month", "Order Month Name"])["Sales"]
      .sum()
      .reset_index()
      .sort_values("Order Month")
)

print("\n========== MONTHLY SALES ==========")
print(monthly_sales)

plt.figure(figsize=(12,5))

plt.plot(
    monthly_sales["Order Month Name"],
    monthly_sales["Sales"],
    marker="o"
)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "../images/monthly_sales_trend.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================================
# 12. Top Products Analysis
# ==========================================================

top_products = df.groupby("Product Name")["Sales"].sum().sort_values(
    ascending=False
).head(10)

print("\n========== TOP 10 PRODUCTS ==========")

print(top_products)

plt.figure(figsize=(12,6))

top_products.plot(
    kind="barh",
    color="purple"
)

plt.title("Top 10 Products by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product")

plt.tight_layout()

plt.savefig(
    "../images/top_products_eda.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



# ==========================================================
# 13. Correlation Heatmap
# ==========================================================

numerical_columns = [
    "Sales",
    "Order Profit Per Order",
    "Benefit per order",
    "Order Item Quantity",
    "Product Price",
    "Days for shipping (real)",
    "Days for shipment (scheduled)"
]

plt.figure(figsize=(10,8))

sns.heatmap(
    df[numerical_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "../images/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# 14. Outlier Detection (post-treatment check)
# ==========================================================
# Sales was already capped in the OUTLIER TREATMENT step above,
# so this boxplot now shows the cleaned/capped distribution,
# not the raw one.

plt.figure(figsize=(8,5))

plt.boxplot(df["Sales"])

plt.title("Sales Distribution After Outlier Capping")
plt.ylabel("Sales")

plt.tight_layout()

plt.savefig(
    "../images/sales_outliers.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()





# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

print("\n========== FEATURE ENGINEERING ==========")

# ----------------------------------------------------------
# 1. Order Year
# ----------------------------------------------------------

df["Order Year"] = df["order date (DateOrders)"].dt.year

# ----------------------------------------------------------
# 2 & 3. Order Month / Order Month Name
# ----------------------------------------------------------
# NOTE: already created above in the Monthly Sales Trend section
# (#11), so not recreating them here to avoid duplicate work.

# ----------------------------------------------------------
# 4. Order Day
# ----------------------------------------------------------

df["Order Day"] = df["order date (DateOrders)"].dt.day

# ----------------------------------------------------------
# 5. Order Weekday
# ----------------------------------------------------------

df["Order Weekday"] = df["order date (DateOrders)"].dt.day_name()

# ----------------------------------------------------------
# 6. Delivery Time (Days)
# ----------------------------------------------------------

df["Delivery Time"] = (
    df["shipping date (DateOrders)"] -
    df["order date (DateOrders)"]
).dt.days

# ----------------------------------------------------------
# 7. Profit Margin (%)
# ----------------------------------------------------------
# Guarding against division by zero in case any Sales value is 0

df["Profit Margin"] = np.where(
    df["Sales"] != 0,
    (df["Order Profit Per Order"] / df["Sales"]) * 100,
    0
)
df["Profit Margin"] = df["Profit Margin"].round(2)

# ----------------------------------------------------------
# 8. Discount Amount
# ----------------------------------------------------------

df["Discount Amount"] = (
    df["Order Item Discount"]
)

# ----------------------------------------------------------
# 9. Average Selling Price
# ----------------------------------------------------------
# Guarding against division by zero in case any Quantity value is 0

df["Average Selling Price"] = np.where(
    df["Order Item Quantity"] != 0,
    df["Sales"] / df["Order Item Quantity"],
    0
)
df["Average Selling Price"] = df["Average Selling Price"].round(2)

# ----------------------------------------------------------
# Display Newly Created Features
# ----------------------------------------------------------

print("\n========== NEW FEATURES ==========")

new_features = [
    "Order Year",
    "Order Month",
    "Order Month Name",
    "Order Day",
    "Order Weekday",
    "Delivery Time",
    "Profit Margin",
    "Discount Amount",
    "Average Selling Price"
]

print(df[new_features].head())

# ----------------------------------------------------------
# Save Dataset with New Features
# ----------------------------------------------------------

df.to_csv(
    "../data/Feature_Engineered_SupplyChainDataset.csv",
    index=False
)

print("\n========== FEATURE ENGINEERING COMPLETED ==========")
print("New dataset saved successfully.")



# ==========================================================
# ONE-HOT ENCODING
# ==========================================================

print("\n========== ONE-HOT ENCODING ==========")

categorical_columns = [
    "Shipping Mode",
    "Customer Segment",
    "Market",
    "Order Status"
]

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True
)

print("Dataset Shape After Encoding:")
print(df.shape)



# ==========================================================
# MULTICOLLINEARITY CHECK
# ==========================================================

print("\n========== MULTICOLLINEARITY CHECK ==========")

corr_matrix = df.select_dtypes(include=np.number).corr().abs()

upper_triangle = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

threshold = 0.80

high_corr = [
    column
    for column in upper_triangle.columns
    if any(upper_triangle[column] > threshold)
]

print("Highly Correlated Columns:")
print(high_corr)


df.drop(
    columns=high_corr,
    inplace=True
)

print("\nDataset Shape After Removing Correlated Features:")
print(df.shape)

# ==========================================================
# SAVE FINAL DATASET
# ==========================================================

df.to_csv(
    "../data/Final_Preprocessed_Dataset.csv",
    index=False
)

print("\n========== FINAL PREPROCESSED DATASET SAVED ==========")