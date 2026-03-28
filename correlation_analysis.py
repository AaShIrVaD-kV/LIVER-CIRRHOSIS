import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv(r'C:\Users\HP\OneDrive\Documents\PROJECTS\LIVER CIRROSIS\cirrhosis.csv')

df.dropna(subset=['Stage'], inplace=True)
df['Stage'] = df['Stage'].astype(int)
df.drop(columns=['ID'], inplace=True, errors='ignore')

le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna('Unknown')
    df[col] = le.fit_transform(df[col])

df.fillna(df.median(numeric_only=True), inplace=True)

corr = df.corr()['Stage'].drop('Stage').sort_values(key=abs, ascending=False)

lines = ['=== Correlation with Stage (absolute, descending) ===']
for feat, val in corr.items():
    lines.append(f'  {feat:<18} {val:+.4f}')

top = corr[corr.abs() > 0.15]
lines.append(f'\n=== Top {len(top)} features (|corr| > 0.15) ===')
lines.append(str(list(top.index)))

output = '\n'.join(lines)
with open('corr_out.txt', 'w', encoding='utf-8') as f:
    f.write(output)
print('Written to corr_out.txt')
