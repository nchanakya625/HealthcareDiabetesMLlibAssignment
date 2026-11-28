$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path "data" | Out-Null
$url = "https://raw.githubusercontent.com/ibag422/Pima-Indians-Diabetes-Database/master/diabetes.csv"
Invoke-WebRequest -Uri $url -OutFile "data/diabetes.csv"
Write-Host "Dataset downloaded to data/diabetes.csv"
