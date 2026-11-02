
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score



df = pd.read_csv('https://raw.githubusercontent.com/DataTalksClub/machine-learning-zoomcamp/main/cohorts/2026/data/course_lead_scoring_2026.csv')



df.columns = df.columns.str.lower().str.replace(' ', '_') # Standardizes column headers.

categorical_columns = list(df.dtypes[df.dtypes == 'object'].index)

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_') # Standardizes object column data but not object data types in this df.


# This safely targets both older 'object' text and newer 'string' text
categorical_columns = list(df.select_dtypes(include=['object', 'string']).columns)

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_') # Standardizes object column data.


# Check missing values are presented in the features.
df.isnull().sum()

# if there are missing values from categorical features, replace them with 'NA'
categorical_cols = ['lead_source', 'industry', 'employment_status', 'location']
df[categorical_cols] = df[categorical_cols].fillna('NA')
df.isnull().sum()


# If there are missing values in numerical features, replace them with 0.0
numerical_cols = ['annual_income', 'lead_score']
df[numerical_cols] = df[numerical_cols].fillna(0.0)
df.isnull().sum()


# If there are missing values in numerical features, replace them with 0.0
numerical_cols = ['annual_income', 'lead_score']
df[numerical_cols] = df[numerical_cols].fillna(0.0)
df.isnull().sum()


from sklearn.model_selection import train_test_split

df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=42)

# Reset the indexes to keep all datasets clean and consistent
df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

# Import Logistic Regression for the classification model
from sklearn.linear_model import LogisticRegression

# Import evaluation metrics for ROC AUC, precision, and recall
from sklearn.metrics import roc_auc_score, precision_score, recall_score

# Extract the target variable from each dataset because 'converted' is the value I want the model to predict
y_train = df_train.converted.values
y_val = df_val.converted.values
y_test = df_test.converted.values

# Remove the target column from the feature datasets to prevent target leakage during model training
del df_train['converted']
del df_val['converted']
del df_test['converted']


# Define the numerical features listed in Question 1 so I can evaluate their individual predictive power using ROC AUC
numerical_features = [
    'lead_score',
    'number_of_courses_viewed',
    'interaction_count',
    'annual_income'
]

# Calculate the ROC AUC score for each numerical feature using the training target as the ground truth
for feature in numerical_features:
    auc = roc_auc_score(y_train, df_train[feature])

    # If the AUC is below 0.5, reverse the feature direction because this indicates a negative relationship with the target
    if auc < 0.5:
        auc = roc_auc_score(y_train, -df_train[feature])

    print(f"{feature}: {auc:.4f}")

# Import the tools I need to split and preprocess the dataset
from sklearn.model_selection import train_test_split, KFold
from sklearn.feature_extraction import DictVectorizer


# Convert each training row into a dictionary so I can use DictVectorizer for one-hot encoding
train_dicts = df_train.to_dict(orient='records')

# Initialize DictVectorizer without creating a sparse matrix to make the transformed feature matrix easier to inspect
dv = DictVectorizer(sparse=False)

# Learn the feature mappings from the training data and transform categorical variables using one-hot encoding
X_train = dv.fit_transform(train_dicts)

# Check the shape of the transformed training matrix
X_train.shape


# Initialize the Logistic Regression model using the exact parameters specified in the homework
model = LogisticRegression(
    solver='liblinear',
    C=1.0,
    max_iter=1000
)

# Train the model using the transformed training data
model.fit(X_train, y_train)


# Check the intercept learned by the Logistic Regression model
model.intercept_[0]


# Convert each validation row into a dictionary using the same structure as the training data
val_dicts = df_val.to_dict(orient='records')

# Transform the validation data using the DictVectorizer that was already fitted on the training dataset
X_val = dv.transform(val_dicts)

# Check the shape of the transformed validation matrix
X_val.shape

# Predict the probability of conversion for each validation observation and keep the probability for the positive class only
y_pred = model.predict_proba(X_val)[:, 1]

# Display the first ten predicted probabilities
y_pred[:12]


# Calculate ROC AUC on the validation dataset to evaluate how well the model ranks converted leads
auc = roc_auc_score(y_val, y_pred)

# Display both the exact score and the value rounded to three decimal places as requested in the homework
print(f"Validation ROC AUC: {auc:.6f}")
print(f"Validation ROC AUC (rounded): {auc:.3f}")


# Create thresholds from 0.00 to 1.00 with a step of 0.01
thresholds = np.arange(0.0, 1.01, 0.01)

# Create an empty list to store precision and recall values calculated for each threshold
scores = []

# Evaluate the model at every threshold
for threshold in thresholds:

    # Convert predicted probabilities into binary predictions
    y_pred_binary = (y_pred >= threshold)

    # Calculate the confusion matrix components
    tp = ((y_pred_binary == 1) & (y_val == 1)).sum()
    fp = ((y_pred_binary == 1) & (y_val == 0)).sum()
    fn = ((y_pred_binary == 0) & (y_val == 1)).sum()

    # Calculate precision while avoiding division by zero
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    # Calculate recall while avoiding division by zero
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # Store the results for this threshold
    scores.append((threshold, precision, recall))


# Convert the threshold results into a DataFrame so I can inspect and analyze them more easily
df_scores = pd.DataFrame(
    scores,
    columns=['threshold', 'precision', 'recall']
)

# Display the first ten rows
df_scores.head(10)


import matplotlib.pyplot as plt


# Plot precision and recall across all evaluated thresholds to see how both metrics change as the decision threshold increases
plt.figure(figsize=(8, 5))

plt.plot(
    df_scores.threshold,
    df_scores.precision,
    label='Precision'
)

plt.plot(
    df_scores.threshold,
    df_scores.recall,
    label='Recall'
)

plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Precision and Recall vs Threshold')
plt.legend()
plt.grid()

plt.show()


# Remove thresholds where both precision and recall are zero because the homework explicitly asks me to ignore these cases
df_nonzero = df_scores[
    ~((df_scores.precision == 0) & (df_scores.recall == 0))
].copy()

# Calculate the absolute difference between precision and recall
df_nonzero['difference'] = abs(
    df_nonzero.precision - df_nonzero.recall
)

# Find the row where precision and recall are closest
best_row = df_nonzero.loc[df_nonzero.difference.idxmin()]

print(f"Threshold: {best_row['threshold']:.2f}")
print(f"Precision: {best_row['precision']:.4f}")
print(f"Recall: {best_row['recall']:.4f}")
print(f"Absolute difference: {best_row['difference']:.6f}")



# Create a reusable function to train the Logistic Regression model so I can apply the same training process to every cross-validation fold
def train(df_train, y_train, C=1.0):

    # Convert the training DataFrame into dictionaries
    train_dicts = df_train.to_dict(orient='records')

    # Create and fit DictVectorizer on the current training fold
    dv = DictVectorizer(sparse=False)
    X_train = dv.fit_transform(train_dicts)

    # Create the Logistic Regression model
    # using the parameters required in the homework
    model = LogisticRegression(
        solver='liblinear',
        C=C,
        max_iter=1000
    )

    # Train the model on the current fold
    model.fit(X_train, y_train)

    # Return both objects because I will need
    # the fitted vectorizer when making predictions
    return dv, model

# Create a reusable function to generate probabilities using the vectorizer and model fitted on the training fold
def predict(df, dv, model):

    # Convert the DataFrame into dictionaries
    dicts = df.to_dict(orient='records')

    # Transform the data using the already fitted vectorizer
    X = dv.transform(dicts)

    # Predict the probability of the positive class
    y_pred = model.predict_proba(X)[:, 1]

    return y_pred


# Check that the target column is still available in the full training dataset before cross-validation
df_full_train.columns

# Reset the index of the full training dataset before generating the cross-validation folds
df_full_train = df_full_train.reset_index(drop=True)

# Initialize 5-fold cross-validation using the exact parameters specified in the homework
kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=1
)

# Create an empty list to store the AUC score from each fold
auc_scores = []

# Iterate through all five train-validation splits
for fold, (train_idx, val_idx) in enumerate(kfold.split(df_full_train), start=1):

    # Select the training and validation parts for the current fold
    df_train_fold = df_full_train.iloc[train_idx].copy()
    df_val_fold = df_full_train.iloc[val_idx].copy()

    # Extract the target variable from both folds
    y_train_fold = df_train_fold.converted.values
    y_val_fold = df_val_fold.converted.values

    # Remove the target column from the feature datasets
    del df_train_fold['converted']
    del df_val_fold['converted']

    # Train the model on the current training fold
    dv_fold, model_fold = train(
        df_train_fold,
        y_train_fold,
        C=1.0
    )

    # Generate probabilities for the current validation fold
    y_pred_fold = predict(
        df_val_fold,
        dv_fold,
        model_fold
    )

    # Calculate ROC AUC for the current fold
    auc = roc_auc_score(y_val_fold, y_pred_fold)

    # Store the score for the final calculation
    auc_scores.append(auc)

    print(f"Fold {fold} AUC: {auc:.4f}")


# Calculate the mean and standard deviation of the ROC AUC scores across all five folds
mean_auc = np.mean(auc_scores)
std_auc = np.std(auc_scores)

print(f"\nMean AUC: {mean_auc:.4f}")
print(f"Standard deviation: {std_auc:.4f}")
print(f"Standard deviation (3 decimals): {std_auc:.3f}")


# Define the C values specified in the homework to compare different levels of regularization
C_values = [0.000001, 0.001, 1]

# Create an empty list to store the cross-validation results
cv_results = []

# Evaluate each C value using the same 5-fold cross-validation setup
for C in C_values:

    # Initialize KFold with the exact parameters required in the homework
    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=1
    )

    # Store the AUC scores obtained for the current C value
    fold_scores = []

    # Iterate through all five folds
    for train_idx, val_idx in kfold.split(df_full_train):

        # Create the training and validation folds
        df_train_fold = df_full_train.iloc[train_idx].copy()
        df_val_fold = df_full_train.iloc[val_idx].copy()

        # Extract the target variable from each fold
        y_train_fold = df_train_fold.converted.values
        y_val_fold = df_val_fold.converted.values

        # Remove the target column from the feature datasets
        del df_train_fold['converted']
        del df_val_fold['converted']

        # Train Logistic Regression using the current C value
        dv_fold, model_fold = train(
            df_train_fold,
            y_train_fold,
            C=C
        )

        # Generate conversion probabilities for the validation fold
        y_pred_fold = predict(
            df_val_fold,
            dv_fold,
            model_fold
        )

        # Calculate ROC AUC for the current validation fold
        auc = roc_auc_score(y_val_fold, y_pred_fold)

        # Store the AUC score
        fold_scores.append(auc)

    # Calculate mean AUC and standard deviation across the five folds
    mean_auc = np.mean(fold_scores)
    std_auc = np.std(fold_scores)

    # Store the results for comparison
    cv_results.append((C, mean_auc, std_auc))

    print(
        f"C={C:<8} "
        f"Mean AUC={mean_auc:.3f} "
        f"Std={std_auc:.3f}"
    )


