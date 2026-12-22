import pandas as pd

df = pd.read_csv("data_pipeline/output/pos_transactions_benchmark.csv")
print(df.shape)
print(df.columns.tolist())
print(df.head())