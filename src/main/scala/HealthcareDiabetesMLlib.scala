import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.classification.{DecisionTreeClassifier, LogisticRegression, RandomForestClassifier}
import org.apache.spark.ml.feature.{Imputer, StandardScaler, VectorAssembler}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.types._
import org.apache.spark.sql.functions._

case class ModelMetrics(
  model: String,
  accuracy: Double,
  precision: Double,
  recall: Double,
  f1Score: Double
)

object HealthcareDiabetesMLlib {

  val featureColumns: Array[String] = Array(
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
  )

  // In this dataset, zero is an invalid/missing sentinel for these measurements.
  // Zero pregnancies is valid, so Pregnancies is deliberately not changed to null.
  val zeroAsMissing: Array[String] =
    Array("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")

  def cleanData(raw: DataFrame): DataFrame = {
    val numeric = featureColumns.foldLeft(raw) { (df, column) =>
      df.withColumn(column, col(column).cast(DoubleType))
    }.withColumn("Outcome", col("Outcome").cast(DoubleType))

    val withNulls = zeroAsMissing.foldLeft(numeric) { (df, column) =>
      df.withColumn(
        column,
        when(col(column).isNull || col(column) === 0.0, lit(null).cast(DoubleType))
          .otherwise(col(column))
      )
    }

    // Remove rows with invalid target labels or missing feature values not handled by imputation.
    withNulls
      .filter(col("Outcome").isin(0.0, 1.0))
      .na.drop("any", featureColumns.filterNot(zeroAsMissing.contains))
  }

  def runModel(
      spark: SparkSession,
      name: String,
      classifier: org.apache.spark.ml.PipelineStage,
      train: DataFrame,
      test: DataFrame
  ): (ModelMetrics, PipelineModel, DataFrame) = {

    val imputedColumns = featureColumns.map(_ + "_imputed")

    val imputer = new Imputer()
      .setInputCols(featureColumns)
      .setOutputCols(imputedColumns)
      .setStrategy("median")

    val assembler = new VectorAssembler()
      .setInputCols(imputedColumns)
      .setOutputCol("rawFeatures")
      .setHandleInvalid("keep")

    val scaler = new StandardScaler()
      .setInputCol("rawFeatures")
      .setOutputCol("features")
      .setWithMean(true)
      .setWithStd(true)

    val pipeline = new Pipeline()
      .setStages(Array(imputer, assembler, scaler, classifier))

    val model = pipeline.fit(train)
    val predictions = model.transform(test).cache()

    def metric(metricName: String): Double =
      new MulticlassClassificationEvaluator()
        .setLabelCol("Outcome")
        .setPredictionCol("prediction")
        .setMetricName(metricName)
        .setMetricLabel(1.0)
        .evaluate(predictions)

    val values = ModelMetrics(
      model = name,
      accuracy = metric("accuracy"),
      precision = metric("precisionByLabel"),
      recall = metric("recallByLabel"),
      f1Score = metric("fMeasureByLabel")
    )

    println(s"\n========== $name ==========")
    predictions.select("Outcome", "prediction", "probability").show(10, truncate = false)
    println(f"Accuracy:  ${values.accuracy}%.4f")
    println(f"Precision: ${values.precision}%.4f")
    println(f"Recall:    ${values.recall}%.4f")
    println(f"F1-score:  ${values.f1Score}%.4f")

    (values, model, predictions)
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("Healthcare Disease Prediction Using Apache Spark MLlib")
      .master(sys.env.getOrElse("SPARK_MASTER", "local[*]"))
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    import spark.implicits._

    val inputPath = if (args.nonEmpty) args(0) else "data/diabetes.csv"
    val outputPath = if (args.length > 1) args(1) else "output"

    try {
      // Load the public Pima Indians Diabetes CSV.
      val raw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("mode", "PERMISSIVE")
        .csv(inputPath)

      println("\n========== DATASET OVERVIEW ==========")
      raw.printSchema()
      println(s"Total records: ${raw.count()}")
      raw.show(10, truncate = false)

      println("\n========== ZERO-ENCODED MISSING VALUES ==========")
      zeroAsMissing.foreach { column =>
        val count = raw.filter(col(column) === 0).count()
        println(s"$column: $count")
      }

      val cleaned = cleanData(raw).cache()
      println(s"\nRows after target validation: ${cleaned.count()}")
      println("Median imputation is applied inside each training pipeline.")
      println("This keeps imputation statistics learned from training data only.")

      val Array(train, test) = cleaned.randomSplit(Array(0.8, 0.2), seed = 42L)
      println(s"Training records: ${train.count()}")
      println(s"Testing records:  ${test.count()}")

      val classifiers: Seq[(String, org.apache.spark.ml.PipelineStage)] = Seq(
        ("Logistic Regression",
          new LogisticRegression()
            .setLabelCol("Outcome")
            .setFeaturesCol("features")
            .setMaxIter(100)
            .setRegParam(0.01)),
        ("Decision Tree",
          new DecisionTreeClassifier()
            .setLabelCol("Outcome")
            .setFeaturesCol("features")
            .setMaxDepth(6)
            .setSeed(42L)),
        ("Random Forest",
          new RandomForestClassifier()
            .setLabelCol("Outcome")
            .setFeaturesCol("features")
            .setNumTrees(80)
            .setMaxDepth(8)
            .setSeed(42L))
      )

      var results = Seq.empty[ModelMetrics]
      var bestModel: PipelineModel = null
      var bestPredictions: DataFrame = null
      var bestName = ""
      var bestF1 = Double.NegativeInfinity

      classifiers.foreach { case (name, classifier) =>
        val (metrics, model, predictions) =
          runModel(spark, name, classifier, train, test)

        results = results :+ metrics
        if (metrics.f1Score > bestF1) {
          bestF1 = metrics.f1Score
          bestModel = model
          bestPredictions = predictions
          bestName = name
        }
      }

      println("\n========== MODEL COMPARISON ==========")
      val metricsDF = results.toDF()
        .orderBy(desc("f1Score"))
      metricsDF.show(truncate = false)
      metricsDF.coalesce(1).write.mode("overwrite")
        .option("header", "true").csv(s"$outputPath/model_metrics")

      println(s"\nBest model based on positive-class F1-score: $bestName")
      bestModel.write.overwrite().save(s"$outputPath/best_model")

      bestPredictions.select("Outcome", "prediction", "probability")
        .coalesce(1).write.mode("overwrite")
        .option("header", "true").csv(s"$outputPath/test_predictions")

      // Example new patient record. Values are illustrative and not real patient data.
      val patientSchema = StructType(featureColumns.map { name =>
        StructField(name, DoubleType, nullable = false)
      })
      val patientRow = Row(2.0, 140.0, 80.0, 30.0, 100.0, 32.5, 0.5, 35.0)
      val newPatient = spark.createDataFrame(
        spark.sparkContext.parallelize(Seq(patientRow)), patientSchema
      )

      println("\n========== EXAMPLE NEW PATIENT PREDICTION ==========")
      newPatient.show(false)
      val patientPrediction = bestModel.transform(newPatient)
      patientPrediction.select("prediction", "probability").show(false)

      val predictedClass = patientPrediction.select("prediction").first().getDouble(0).toInt
      println(if (predictedClass == 1)
        "Model output: diabetes-positive class (1)"
      else
        "Model output: diabetes-negative class (0)")

      println("\nIMPORTANT: This is an educational ML demonstration, not a medical diagnosis.")
      println("Do not use the model output for clinical decisions.")
      println(s"Saved best model and outputs under: $outputPath")
      println("Spark UI (while running): http://localhost:4040")
      println(s"Spark version: ${spark.version}")
      println(s"Application ID: ${spark.sparkContext.applicationId}")

    } finally {
      spark.stop()
    }
  }
}
