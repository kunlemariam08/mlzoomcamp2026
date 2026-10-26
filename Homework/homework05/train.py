#!/usr/bin/env python
# coding: utf-8

# ## Homework 5: Deploying Machine Learning Models
# 
# This homework uses a frozen lead-scoring release for the 2026 cohort. The
# artifact, dataset checksum, training script, API, and container definition are
# in this directory. No prior-cohort model or generated answer set is used.
# 
# The model was trained from
# [`course_lead_scoring_2026.csv`](../../data/course_lead_scoring_2026.csv) with
# the following observable features:
# 
# | Feature | Type | Missing-value rule |
# | --- | --- | --- |
# | `lead_source` | categorical | `NA` |
# | `industry` | categorical | `NA` |
# | `employment_status` | categorical | `NA` |
# | `location` | categorical | `NA` |
# | `number_of_courses_viewed` | integer | training-set median |
# | `annual_income` | number | training-set median |
# | `interaction_count` | integer | training-set median |
# | `lead_score` | number | training-set median |
# 
# We use a `DictVectorizer` followed by
# `LogisticRegression(solver="liblinear", C=1.0)`. The training script records
# the data checksum and imputation values in `model_metadata.json`.
# `lead_score` is available before conversion and `converted` is the target.
# 
# ## Setup
# 
# Use Python 3.11.15 and `uv`:
# 
# ```bash
# cd cohorts/2026/homework/05-deployment
# uv sync --locked
# uv run python smoke_test.py
# ```
# 
# The smoke test loads the checked-in model and verifies that inference is
# deterministic. Check the artifact before using it:
# 
# ```bash
# sha256sum pipeline.bin
# ```
# 
# It must be:
# 
# ```text
# 1646bbdcd38d4f044da6b630c5b332c93a314245a8c21929011c42de51f629f1  pipeline.bin
# ```
# 
# ## Question 1 — environment check
# 
# Run `uv --version` and record the version in your notes. This is a setup check,
# not a graded answer: your local `uv` version is not a property of the model.
# 
# ## Question 2 — locked dependency
# 
# Open `pyproject.toml` and `uv.lock`. Which Scikit-Learn version is part of the
# 2026 reference environment?
# 
# - `1.6.1`
# - `1.7.2`
# - `1.8.0`
# - `2.0.0`
# 
# Do not regenerate the lockfile for the graded run; use `uv sync --locked`.
# 
# ## Question 3 — load the model
# 
# Write a Python script that loads `pipeline.bin` with `pickle` and calls
# `predict_proba` for this lead:
# 
# ```json
# {
#   "lead_source": "paid_ads",
#   "industry": "technology",
#   "employment_status": "employed",
#   "location": "north_america",
#   "number_of_courses_viewed": 2,
#   "annual_income": 79276.0,
#   "interaction_count": 4,
#   "lead_score": 0.41
# }
# ```
# 
# Report the probability of conversion rounded to three decimal places. The
# grader accepts an absolute error of at most `0.005`; do not choose the nearest
# answer from a list.
# 
# ## Question 4 — serve the model
# 
# Start the provided API:
# 
# ```bash
# uv run uvicorn predict:app --host 0.0.0.0 --port 9696
# ```
# 
# The API has `GET /health` and `POST /predict`. Send this second lead:
# 
# ```json
# {
#   "lead_source": "organic_search",
#   "industry": "technology",
#   "employment_status": "employed",
#   "location": "europe",
#   "number_of_courses_viewed": 4,
#   "annual_income": 80304.0,
#   "interaction_count": 7,
#   "lead_score": 0.74
# }
# ```
# 
# For example:
# 
# ```bash
# curl -s http://localhost:9696/predict \
#   -H 'Content-Type: application/json' \
#   -d '{
#     "lead_source": "organic_search",
#     "industry": "technology",
#     "employment_status": "employed",
#     "location": "europe",
#     "number_of_courses_viewed": 4,
#     "annual_income": 80304.0,
#     "interaction_count": 7,
#     "lead_score": 0.74
#   }'
# ```
# 
# Report `conversion_probability` rounded to three decimal places. The same
# `0.005` absolute tolerance applies. The response must contain a probability in
# `[0, 1]` and a boolean `conversion` field.
# 
# ## Container
# 
# The checked-in `Dockerfile` is the canonical 2026 container configuration. It uses
# Python `3.11.15-slim-bookworm`, `uv 0.10.11`, and the checked-in `uv.lock`.
# It copies the frozen artifact and starts the API on port `9696`.
# 
# Build and run it:
# 
# ```bash
# docker build -t zoomcamp-model:2026-hw5 .
# docker run --rm -p 9696:9696 zoomcamp-model:2026-hw5
# ```
# 
# ## Question 5 — look at the container configuration
# 
# Which Python base-image tag is declared in the Dockerfile?
# 
# - `python:3.9-slim-bullseye`
# - `python:3.11.15-slim-bookworm`
# - `python:3.12-slim-bookworm`
# - `python:3.13.10-slim-bookworm`
# 
# This question checks a version-controlled declaration. The displayed size of a
# local Docker image is not graded because it varies by platform, architecture,
# Docker version, and cached layers.
# 
# ## Question 6 — run the container
# 
# Run the same request from Question 4 against the container. You can use the
# provided smoke client:
# 
# ```bash
# python q6_test.py
# ```
# 
# Report `conversion_probability` rounded to three decimal places. The expected
# result is the same reference inference as Question 4, with the same `0.005`
# absolute tolerance. Also verify that:
# 
# ```bash
# curl -s http://localhost:9696/health
# ```
# 
# returns `{"status":"ok", ...}` and the model checksum recorded in
# `model_metadata.json`.
# 
# ## Learning in Public
# 
# Share what you learned from this homework in a short post, screenshot, or
# terminal recording. Use `#mlzoomcamp`, tag Alexey Grigorev or DataTalksClub, and
# submit the post link with your homework. Remove credentials, private data, and
# other secrets before you publish logs or configuration.
# 
# See the [learning in public guide](https://datatalks.club/docs/courses/zoomcamp-logistics/learning-in-public/) for more
# ideas and examples.
# 
# ### Example post for LinkedIn
# 
# ```text
# 🚀 Completed Module 5 of Machine Learning Zoomcamp 2026!
# 
# I packaged a frozen ML model behind a FastAPI service, checked its response,
# and ran the same prediction through a reproducible Docker container.
# 
# My repo: <LINK>
# 
# #mlzoomcamp @Alexey Grigorev
# ```
# 
# ### Example post for X
# 
# ```text
# Packaged an ML model as an API in Module 5 of #mlzoomcamp.
# 
# ✅ Checked the pinned model artifact
# ✅ Served predictions with FastAPI
# ✅ Built and tested the Docker image
# 
# My repo: <LINK>
# ```
# 
# ## Submit the results
# 
# Submit the results here:
# <https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw05>.
# 
# Submit numeric probabilities to three decimal places. The tolerance is part of
# the grading policy, so numeric answers use the stated tolerance.

# In the previous homework we trained a model for the 2026 lead-scoring dataset and evaluated it. Now let's deploy it

# In[1]:


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


# In[2]:


df = pd.read_csv('https://raw.githubusercontent.com/DataTalksClub/machine-learning-zoomcamp/main/cohorts/2026/data/course_lead_scoring_2026.csv')


# In[3]:


df.columns = df.columns.str.lower().str.replace(' ', '_') # Standardizes column headers.

categorical_columns = list(df.dtypes[df.dtypes == 'object'].index)

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_') # Standardizes object column data but not object data types in this df.


# In[4]:


# This safely targets both older 'object' text and newer 'string' text
categorical_columns = list(df.select_dtypes(include=['object', 'string']).columns)

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_') # Standardizes object column data.


# In[5]:


# Check missing values are presented in the features.
df.isnull().sum()


# In[6]:


# if there are missing values from categorical features, replace them with 'NA'
categorical_cols = ['lead_source', 'industry', 'employment_status', 'location']
df[categorical_cols] = df[categorical_cols].fillna('NA')
df.isnull().sum()


# In[7]:


# If there are missing values in numerical features, replace them with 0.0
numerical_cols = ['annual_income', 'lead_score']
df[numerical_cols] = df[numerical_cols].fillna(0.0)
df.isnull().sum()


# In[8]:


# If there are missing values in numerical features, replace them with 0.0
numerical_cols = ['annual_income', 'lead_score']
df[numerical_cols] = df[numerical_cols].fillna(0.0)
df.isnull().sum()


# In[9]:


from sklearn.model_selection import train_test_split

df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=42)

# Reset the indexes to keep all datasets clean and consistent
df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)


# In[10]:


# Import Logistic Regression for the classification model
from sklearn.linear_model import LogisticRegression

# Import evaluation metrics for ROC AUC, precision, and recall
from sklearn.metrics import roc_auc_score, precision_score, recall_score


# In[22]:


# Extract the target variable from each dataset because 'converted' is the value I want the model to predict
y_train = df_train.converted.values
y_val = df_val.converted.values
y_test = df_test.converted.values

# Remove the target column from the feature datasets to prevent target leakage during model training
del df_train['converted']
del df_val['converted']
del df_test['converted']



# In[23]:


# Define the numerical features listed in Question 1 so I can evaluate their individual predictive power using ROC AUC
numerical_features = [
    'lead_score',
    'number_of_courses_viewed',
    'interaction_count',
    'annual_income'
]


# In[24]:


# Calculate the ROC AUC score for each numerical feature using the training target as the ground truth
for feature in numerical_features:
    auc = roc_auc_score(y_train, df_train[feature])

    # If the AUC is below 0.5, reverse the feature direction because this indicates a negative relationship with the target
    if auc < 0.5:
        auc = roc_auc_score(y_train, -df_train[feature])

    print(f"{feature}: {auc:.4f}")


# In[25]:


# Import the tools I need to split and preprocess the dataset
from sklearn.model_selection import train_test_split, KFold
from sklearn.feature_extraction import DictVectorizer


# In[26]:


# Convert each training row into a dictionary so I can use DictVectorizer for one-hot encoding
train_dicts = df_train.to_dict(orient='records')

# Initialize DictVectorizer without creating a sparse matrix to make the transformed feature matrix easier to inspect
dv = DictVectorizer(sparse=False)

# Learn the feature mappings from the training data and transform categorical variables using one-hot encoding
X_train = dv.fit_transform(train_dicts)

# Check the shape of the transformed training matrix
X_train.shape


# In[27]:


# Initialize the Logistic Regression model using the exact parameters specified in the homework
model = LogisticRegression(
    solver='liblinear',
    C=1.0,
    max_iter=1000
)

# Train the model using the transformed training data
model.fit(X_train, y_train)


# In[28]:


# Check the intercept learned by the Logistic Regression model
model.intercept_[0]



# In[29]:


# Convert each validation row into a dictionary using the same structure as the training data
val_dicts = df_val.to_dict(orient='records')

# Transform the validation data using the DictVectorizer that was already fitted on the training dataset
X_val = dv.transform(val_dicts)

# Check the shape of the transformed validation matrix
X_val.shape


# In[30]:


# Predict the probability of conversion for each validation observation and keep the probability for the positive class only
y_pred = model.predict_proba(X_val)[:, 1]

# Display the first ten predicted probabilities
y_pred[:12]


# In[31]:


# Calculate ROC AUC on the validation dataset to evaluate how well the model ranks converted leads
auc = roc_auc_score(y_val, y_pred)

# Display both the exact score and the value rounded to three decimal places as requested in the homework
print(f"Validation ROC AUC: {auc:.6f}")
print(f"Validation ROC AUC (rounded): {auc:.3f}")


# In[34]:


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


# In[35]:


# Convert the threshold results into a DataFrame so I can inspect and analyze them more easily
df_scores = pd.DataFrame(
    scores,
    columns=['threshold', 'precision', 'recall']
)

# Display the first ten rows
df_scores.head(10)


# In[36]:


import matplotlib.pyplot as plt


# In[37]:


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


# In[38]:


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



# In[39]:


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


# In[40]:


# Create a reusable function to generate probabilities using the vectorizer and model fitted on the training fold
def predict(df, dv, model):

    # Convert the DataFrame into dictionaries
    dicts = df.to_dict(orient='records')

    # Transform the data using the already fitted vectorizer
    X = dv.transform(dicts)

    # Predict the probability of the positive class
    y_pred = model.predict_proba(X)[:, 1]

    return y_pred


# In[41]:


# Check that the target column is still available in the full training dataset before cross-validation
df_full_train.columns


# In[42]:


# Reset the index of the full training dataset before generating the cross-validation folds
df_full_train = df_full_train.reset_index(drop=True)


# In[43]:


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



# In[44]:


# Calculate the mean and standard deviation of the ROC AUC scores across all five folds
mean_auc = np.mean(auc_scores)
std_auc = np.std(auc_scores)

print(f"\nMean AUC: {mean_auc:.4f}")
print(f"Standard deviation: {std_auc:.4f}")
print(f"Standard deviation (3 decimals): {std_auc:.3f}")



# In[45]:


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


# In[ ]:




