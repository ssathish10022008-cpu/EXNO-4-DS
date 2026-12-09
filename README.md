# EXNO:4-DS
# AIM:
To read the given data and perform Feature Scaling and Feature Selection process and save the
data to a file.

# ALGORITHM:
STEP 1:Read the given Data.
STEP 2:Clean the Data Set using Data Cleaning Process.
STEP 3:Apply Feature Scaling for the feature in the data set.
STEP 4:Apply Feature Selection for the feature in the data set.
STEP 5:Save the data to the file.

# FEATURE SCALING:
1. Standard Scaler: It is also called Z-score normalization. It calculates the z-score of each value and replaces the value with the calculated Z-score. The features are then rescaled with x̄ =0 and σ=1
2. MinMaxScaler: It is also referred to as Normalization. The features are scaled between 0 and 1. Here, the mean value remains same as in Standardization, that is,0.
3. Maximum absolute scaling: Maximum absolute scaling scales the data to its maximum value; that is,it divides every observation by the maximum value of the variable.The result of the preceding transformation is a distribution in which the values vary approximately within the range of -1 to 1.
4. RobustScaler: RobustScaler transforms the feature vector by subtracting the median and then dividing by the interquartile range (75% value — 25% value).

# FEATURE SELECTION:
Feature selection is to find the best set of features that allows one to build useful models. Selecting the best features helps the model to perform well.
The feature selection techniques used are:
1.Filter Method
2.Wrapper Method
3.Embedded Method

# CODING AND OUTPUT:
```
# FEATURE TRANSFORMATION - TITANIC DATASET

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.preprocessing import PowerTransformer

# Step 2: Load Dataset
data = sns.load_dataset('titanic')

# Step 3: Check Fare Column
print("Fare Information:\n", data['fare'].describe())
print("Missing Values:", data['fare'].isnull().sum())
print("Zero Values:", (data['fare'] == 0).sum())

# Step 4: Store Original Fare
fare_data = pd.DataFrame()
fare_data['fare'] = data['fare']

# Step 5: Feature Transformations
fare_data['log_fare'] = np.log1p(data['fare'])

fare_data['reciprocal_fare'] = np.where(
    data['fare'] > 0, 1 / data['fare'], np.nan
)

fare_data['sqrt_fare'] = np.sqrt(data['fare'])

fare_data['square_fare'] = np.square(data['fare'])

positive_fare = data['fare'] > 0

fare_data['boxcox_fare'] = np.nan

fare_data.loc[positive_fare, 'boxcox_fare'] = stats.boxcox(
    data.loc[positive_fare, 'fare']
)[0]

pt = PowerTransformer(method='yeo-johnson')

fare_data['yeojohnson_fare'] = pt.fit_transform(
    data[['fare']]
)

# Step 6: Display All Values in One DataFrame
print("\nTransformed Fare Data:")
print(fare_data.head(10))

# Step 7: Visualize All Transformations in One Graph
fare_data.plot(
    kind='hist',
    bins=30,
    alpha=0.5,
    figsize=(12, 6),
    title='Comparison of Fare Transformations'
)

plt.xlabel('Fare Values')
plt.ylabel('Frequency')
plt.show()

# Step 8: Compare Skewness
print("\nSkewness Comparison:")
print(fare_data.skew())


```
<img width="872" height="800" alt="Screenshot 2026-12-01 152608" src="https://github.com/user-attachments/assets/59de7e37-8c42-4cda-bf4e-214383f58452" />


<img width="1232" height="691" alt="Screenshot 2026-12-01 152628" src="https://github.com/user-attachments/assets/e6a35cc7-85ec-4e96-99b5-efa2ed609361" />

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
