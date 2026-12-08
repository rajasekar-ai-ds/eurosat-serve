import pytest
from types import SimpleNamespace
from pyfunc_model import EuroSATModel
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def test_model_no_image():
    m = EuroSATModel()
    p = SimpleNamespace(artifacts={
        'weights': BASE_DIR / "models/best.pt", 'classes':  BASE_DIR / "models/classes.json"})
    df = pd.DataFrame({"image": pd.Series([], dtype="object")})
    with pytest.raises(ValueError, match="no image"):
        m.predict(p, df)


