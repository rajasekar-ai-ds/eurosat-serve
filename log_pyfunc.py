import mlflow
from pathlib import Path
import base64
from pyfunc_model import EuroSATModel
import pandas as pd

mlflow.set_tracking_uri(uri="sqlite:///mlflow.db")
mlflow.set_experiment(experiment_name="eurosat-serve-exp")

BASE_DIR = Path(__file__).resolve().parent
SAMPLES = [BASE_DIR / "samples" / "Forest_9.jpg", BASE_DIR / "samples" / "Highway_1899.jpg"]

base64_strs = []

for sample in SAMPLES:
    bytes_read = sample.read_bytes()
    base64_strs.append(base64.b64encode(bytes_read).decode("ascii"))

df = pd.DataFrame({
    "image" : base64_strs
})


with mlflow.start_run():
    model_info = mlflow.pyfunc.log_model(name="model", python_model=EuroSATModel(), artifacts={
        'weights': "models/best.pt", 'classes': "models/classes.json"
    },
        input_example=df.head(1), code_paths=["pyfunc_model.py"])

model = mlflow.pyfunc.load_model(model_info.model_uri)
# print(model.predict(df))
#
# print(model.predict(df))
#
#
# print(model.predict(df))

df2 = pd.DataFrame({
    'image': []
})
print(df2.info())
print(model.predict(df2))