import pytest
from PIL import Image
import io
from pathlib import Path
from starlette.testclient import TestClient
from app import app, WEIGHTS_PATH
import os
import logging
import app as app_module

BASE_DIR = Path(__file__).resolve().parent.parent

def in_ci():
    return os.getenv("CI") == 'true'

def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200

def test_predict(client):
    with open(f"{BASE_DIR / "samples" / "Forest_9.jpg"}", "rb") as f:
        img_bytes = f.read()

    r = client.post(
        '/predict',
        files={'file': ("Forest_9.jpg", img_bytes, "image/jpeg")},
    )

    assert r.status_code == 200
    body = r.json()

    assert body['confidence'] == pytest.approx(0.9428, abs=1e-3)

    assert body['class_name'] == 'HerbaceousVegetation'

def test_predict_reject_non_image_content_type(client):
    content = b"This is a content"

    r = client.post(
        '/predict',
        files={'file': ("notes.txt", content, "text/plain")}
    )


    detail = r.json()["detail"]

    assert detail == "Declared content type doesn't start with image/"
    assert r.status_code == 415



def test_predict_reject_non_image_actual_content(client):
    content = b"This is a content"
    r = client.post(
        '/predict',
        files={'file':("notes.txt", content, "image/jpeg")}
    )

    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail == "Uploaded file is not in the expected type"

def test_predict_reject_empty_file(client):
    content = b""
    r = client.post(
        '/predict',
        files={'file':("no-file", content, "image/jpeg")}
    )

    assert r.status_code == 400
    detail = r.json()['detail']
    assert detail == "Data is empty"



def test_predict_no_file(client):
    r = client.post('/predict')
    assert r.status_code == 422



def test_preprocess_grayscale_200(client):
    img = Image.new("L", (64, 64))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    png_bytes = buf.getvalue()

    r = client.post(
        '/predict',
        files={'file' : ("gray.png", png_bytes, 'image/png')}
    )

    assert r.status_code == 200
    body = r.json()
    assert body['class_name'] == 'HerbaceousVegetation'


FILE_PATH = BASE_DIR / "samples" / "Highway_1899.jpg"


@pytest.mark.skipif(not WEIGHTS_PATH.exists() and not in_ci() , reason='weights not pulled - run dvc pull to enable')
def test_real_model_prediction():

    if not WEIGHTS_PATH.exists():
        pytest.fail("weights missing in CI , does the dvc pull step actually run?")
    with TestClient(app) as c:
        with open(FILE_PATH, 'rb') as f:
            content = f.read()
        r = c.post(
            '/predict',
            files={'file' : ("Highway_1899.jpg", content, "image/jpeg")}
        )

    assert r.status_code == 200
    body = r.json()
    assert body["class_name"] == "Highway"

    assert body['confidence'] > 0.9

def test_log_req_id(client):

    r = client.get('/health')
    header = r.headers
    assert "x-request-id" in header
    assert int(header['x-request-id'], 16)
    assert len(header['x-request-id']) == 32

def test_prediction_log_fields(client, caplog):
    caplog.set_level(logging.INFO)
    with open("samples/Forest_9.jpg", "rb") as f:
        img_bytes = f.read()

    r = client.post(
        '/predict',
        files={'file': ("Forest_9.jpg", img_bytes, "image/jpeg")},
    )
    assert r.status_code == 200
    prediction_records = [record for record in caplog.records if record.getMessage() == 'prediction']
    assert len(prediction_records) == 1
    record_0 = prediction_records[0]
    assert record_0.fields
    assert {'class_name', 'confidence','inference_ms', 'model_ms', 'content_type', 'size_bytes','img_width', 'img_height'} <= record_0.fields.keys()


def test_unhandled_error_is_logged(client, monkeypatch, caplog):
    def patch_timed_predict(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(app_module, "_timed_predict", patch_timed_predict)
    with open("samples/Forest_9.jpg", "rb") as f:
        img_bytes = f.read()


    with pytest.raises(RuntimeError, match="boom"):
         client.post(
            "/predict",
            files={"file": ("Forest_9.jpg", img_bytes, "image/jpeg")},
        )
    records = [r for r in caplog.records if r.getMessage() == 'unhandled error']
    assert len(records) == 1
    r = records[0]
    assert {'status', 'total_ms'} <= r.fields.keys()
    assert r.fields['status'] == 500






