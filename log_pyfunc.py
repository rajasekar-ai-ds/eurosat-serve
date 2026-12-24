import mlflow
from pathlib import Path
import base64
from pyfunc_model import EuroSATModel
import pandas as pd



BASE_DIR = Path(__file__).resolve().parent
SAMPLES = [BASE_DIR / "samples" / "Forest_9.jpg", BASE_DIR / "samples" / "Highway_1899.jpg"]
MLFLOW_URI = f"sqlite:///{BASE_DIR / 'mlflow.db'}"
WEIGHTS = BASE_DIR / "models" / "best.pt"
CLASSES = BASE_DIR / "models" / "classes.json"
PYFUNC_MODEL_PATH = BASE_DIR / "pyfunc_model.py"
REQUIREMENTS_PATH = BASE_DIR / "model-requirements.txt"

mlflow.set_tracking_uri(uri=MLFLOW_URI)
mlflow.set_experiment(experiment_name="eurosat-serve-exp")

base64_strs = []

for sample in SAMPLES:
    bytes_read = sample.read_bytes()
    base64_strs.append(base64.b64encode(bytes_read).decode("ascii"))

df = pd.DataFrame({
    "image" : base64_strs
})



with mlflow.start_run():
    model_info = mlflow.pyfunc.log_model(name="model", python_model=EuroSATModel(), artifacts={
        'weights': str(WEIGHTS), 'classes': str(CLASSES)
    },
        input_example=df.head(1), code_paths=[str(PYFUNC_MODEL_PATH)], pip_requirements=str(REQUIREMENTS_PATH))

model = mlflow.pyfunc.load_model(model_info.model_uri)
print(model.predict(df))
