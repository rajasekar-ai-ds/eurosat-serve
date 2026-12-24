from types import SimpleNamespace
import mlflow
import torch
import torch.nn as nn
from torchvision import models, transforms
import json
import base64
import io
from PIL import Image
import pandas as pd
from pathlib import Path
import pytest


class EuroSATModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        print("load_context called")
        with open(context.artifacts['classes']) as f:
            self.class_names = json.load(f)
        self.device = torch.device("cpu")
        state_dict = torch.load(context.artifacts["weights"], map_location=self.device, weights_only=True)
        self.model = models.resnet18()
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, context, model_input, params=None):
        if len(model_input['image'])== 0:
            raise ValueError("The batch contains no image")
        preprocessed_tensors = []
        for b64_str in model_input["image"]:
            img_raw_bytes = base64.b64decode(b64_str)
            wrapped_input = io.BytesIO(img_raw_bytes)
            image = Image.open(wrapped_input).convert("RGB")
            preprocessed_tensors.append(self.transforms(image))
        tensor_batch = torch.stack(preprocessed_tensors, dim=0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor_batch)
            probs = torch.softmax(logits, dim=1)
            values, indices = probs.max(dim=1)
            classes, confidences = [], []
        for idx, value in zip(indices.tolist(), values.tolist()):
            classes.append(self.class_names[idx])
            confidences.append(value)

        return pd.DataFrame({"class_name" : classes, "confidence": confidences})

    def __getstate__(self) -> object:
        state = self.__dict__.copy()
        state.pop("model", None)
        state.pop("transforms", None)
        state.pop("class_names", None)
        return state







