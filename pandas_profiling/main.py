import pandas as pd
from pandas_profiling import ProfileReport

df = pd.read_csv('/Users/abk/workspace/ML/train.csv')

prof = ProfileReport(df)
prof._to_file(output_file='output.html')