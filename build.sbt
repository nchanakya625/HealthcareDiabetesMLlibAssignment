ThisBuild / scalaVersion := "2.12.18"
ThisBuild / version := "1.0.0"
ThisBuild / organization := "assignment.healthcare"

lazy val root = (project in file("."))
  .settings(
    name := "HealthcareDiabetesMLlib",
    libraryDependencies += "org.apache.spark" %% "spark-mllib" % "3.5.5"
  )
