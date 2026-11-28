# Assignment 3: Healthcare Disease Prediction Using Apache Spark MLlib

## 1. Aim
To build a distributed binary classification workflow using Spark MLlib and compare Logistic Regression, Decision Tree and Random Forest classifiers.

## 2. Dataset
The project uses the Pima Indians Diabetes Dataset. The CSV mirror contains 768 records, eight numeric input attributes and one target attribute (`Outcome`). The target is 0 or 1. The public raw CSV URL is:

https://raw.githubusercontent.com/ibag422/Pima-Indians-Diabetes-Database/master/diabetes.csv

## 3. Input features and target
Features:
- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

Target: `Outcome` (0 = diabetes-negative class; 1 = diabetes-positive class).

## 4. Data preprocessing
The program casts the input columns to numeric types. In this dataset, zero is used as a missing-value code for Glucose, BloodPressure, SkinThickness, Insulin and BMI. Those zero values are changed to null. Zero pregnancies is retained because it is a valid value. Median imputation is fitted as a stage in each model pipeline, so the median values are learned from the training data only and then applied to the test data.

## 5. MLlib pipeline
Each model uses these stages:
1. `Imputer` — fills missing numeric feature values using the median.
2. `VectorAssembler` — combines the eight feature columns into one feature vector.
3. `StandardScaler` — standardizes the assembled feature vector.
4. Classifier — Logistic Regression, Decision Tree or Random Forest.

## 6. Training and testing
The cleaned data is split into 80% training and 20% testing using a fixed random seed (42) for reproducibility. All three models are trained on the same training subset and evaluated on the same testing subset.

## 7. Evaluation measures
- Accuracy = correct predictions / all predictions.
- Precision (positive class) = TP / (TP + FP).
- Recall (positive class) = TP / (TP + FN).
- F1-score = 2 × Precision × Recall / (Precision + Recall).

The program calculates accuracy, positive-class precision, positive-class recall and positive-class F1-score using Spark's `MulticlassClassificationEvaluator`. The model with the highest positive-class F1-score is selected. Record the metric table produced by your actual execution in the final submission; results can vary with Spark version and data split details.

## 8. Model comparison
The program compares:
- Logistic Regression: linear classification model that estimates class probability.
- Decision Tree: learns a sequence of feature-based decision rules.
- Random Forest: combines multiple decision trees to reduce variance and improve generalization.

The output table is saved under `output/model_metrics/`.

## 9. New patient prediction
The code passes one illustrative feature record through the selected best pipeline and prints the predicted class and probability vector. The example values are fictional and are included only to demonstrate inference.

## 10. Distributed MLlib processing
Spark divides the dataset into partitions and executes data transformations and model operations across available executors. MLlib estimators and transformers operate on Spark DataFrames, allowing the workflow to scale beyond a single machine when a cluster is configured. The Driver coordinates the job, the cluster manager allocates resources, and executors process partitions.

## 11. Conclusion and limitations
This assignment demonstrates data preprocessing, feature engineering, scaling, model training, evaluation and prediction with Spark MLlib. The Pima dataset is a historical educational dataset with a narrow population and should not be treated as representative of every patient. The model is not a medical diagnostic tool and must not be used for clinical decisions.
