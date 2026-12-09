# EXNO:4-DS
<img width="367" height="222" alt="Screenshot 2026-12-01 152640" src="https://github.com/user-attachments/assets/2fd28f49-15a1-4aa8-a674-a9defdbdb97c" />

```

# Step 1: Import Libraries
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# Step 2: Load Dataset
data = sns.load_dataset('titanic')

# Rename sex column as gender
data.rename(columns={'sex': 'gender'}, inplace=True)

# Step 3: Create a Copy
encoded_data = data.copy()

# Step 4: Label Encoding
le = LabelEncoder()
encoded_data['gender_label'] = le.fit_transform(encoded_data['gender'])

# Step 5: Ordinal Encoding
oe = OrdinalEncoder(categories=[[1, 2, 3]])
encoded_data['pclass_ordinal'] = oe.fit_transform(encoded_data[['pclass']])

# Step 6: One-Hot Encoding
onehot = pd.get_dummies(encoded_data['embarked'], prefix='embarked', dtype=int)
encoded_data = pd.concat([encoded_data, onehot], axis=1)

# Step 7: Binary Encoding
gender_num = encoded_data['gender'].map({'female': 1, 'male': 2})
encoded_data['gender_binary'] = gender_num.apply(lambda x: format(x, '02b'))

# Step 8: Frequency Encoding
freq = encoded_data['embarked'].value_counts(normalize=True)
encoded_data['embarked_frequency'] = encoded_data['embarked'].map(freq)

# Step 9: Target Encoding
target = encoded_data.groupby('gender')['survived'].mean()
encoded_data['gender_target'] = encoded_data['gender'].map(target)

# Step 10: Count Encoding
count = encoded_data['embarked'].value_counts()
encoded_data['embarked_count'] = encoded_data['embarked'].map(count)

# Step 11: Display Results
print("\nOriginal and Encoded Features:")
print(encoded_data[
    ['gender', 'gender_label', 'gender_binary',
     'pclass', 'pclass_ordinal',
     'embarked', 'embarked_C', 'embarked_Q', 'embarked_S',
     'embarked_frequency', 'embarked_count', 'gender_target']
].head(10))

# Step 12: Save Dataset
encoded_data.to_csv('titanic_encoded.csv', index=False)

print("\nEncoded Dataset Saved Successfully!")

```


<img width="861" height="842" alt="Screenshot 2026-12-01 153808" src="https://github.com/user-attachments/assets/02249dcf-0e39-4646-8905-b51215b218c4" />


# RESULT:
       
The program has been excecuted successfully and the results were obtained.
