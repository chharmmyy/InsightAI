from data_engine.loader import load_dataset
from data_engine.profiler import generate_profile


df = load_dataset("data/sales_data.csv")

profile = generate_profile(df)

print("Dataset Profile:")
print(profile)