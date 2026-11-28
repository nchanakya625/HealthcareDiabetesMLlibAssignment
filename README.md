# Assignment 3 — Healthcare Disease Prediction Using Apache Spark MLlib

## Dataset
Pima Indians Diabetes Dataset (768 rows, 8 numeric features + binary Outcome).
Public CSV mirror: https://raw.githubusercontent.com/ibag422/Pima-Indians-Diabetes-Database/master/diabetes.csv

Download it on Windows PowerShell from the project root:

```powershell
.\scripts\download_dataset.ps1
```

Or download the CSV in a browser from the raw URL above and save it as `data/diabetes.csv`.

## Requirements
- JDK 8/11/17 (JDK 17 recommended)
- Scala 2.12.18
- sbt 1.10.7
- Apache Spark MLlib 3.5.5 (resolved by sbt)

## Run

```powershell
sbt compile
sbt "run data/diabetes.csv output"
```

If `sbt` is not recognized, install SBT from https://www.scala-sbt.org/download.html, restart PowerShell, and verify with `sbt --version`.

## Pipeline
1. Read the CSV into a Spark DataFrame.
2. Cast input features and target to numeric types.
3. Treat zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI as missing sentinels. Zero Pregnancies remains valid.
4. Use MLlib `Imputer` with median strategy. It is fitted inside each pipeline on training data only.
5. Assemble the imputed features with `VectorAssembler`.
6. Scale features with `StandardScaler`.
7. Train Logistic Regression, Decision Tree and Random Forest models.
8. Evaluate test predictions using accuracy and positive-class precision, recall and F1-score.
9. Select the best model by positive-class F1-score and save it.
10. Apply the selected model to one illustrative new patient record.

## Output
The program writes:
- `output/model_metrics/`
- `output/test_predictions/`
- `output/best_model/`

Spark writes CSV output as a folder containing part files and metadata, not as one single CSV file.

## Spark UI
While the program is running, open `http://localhost:4040`. Inspect Jobs and Stages for distributed execution and DAG details. The UI closes after the application exits.

## Important limitations
The Pima dataset is a historical teaching dataset with a narrow population. It is not representative of all patients. The model is for coursework only, not for diagnosis, treatment, or clinical decisions. Performance values must be taken from your actual run; they are not hard-coded into this project.
