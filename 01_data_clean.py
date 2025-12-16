from utils.data_cleaning import data_cleaning
import pandas as pd

df=pd.read_csv("data/delivery_time.csv")

cleaned_df = data_cleaning(df)

cleaned_df.to_csv("data/cleaned_data.csv")