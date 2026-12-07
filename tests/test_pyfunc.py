import pytest
from types import SimpleNamespace
from pyfunc_model import EuroSATModel
import pandas as pd


def test_model_no_image():
    m = EuroSATModel()
    p = SimpleNamespace(artifacts={
        'weights': "models/best.pt", 'classes': "models/classes.json"})
    df = pd.DataFrame({"image": pd.Series([], dtype="object")})
    with pytest.raises(ValueError, match="no image"):
        m.predict(p, df)


