"""Upload-flow tests for the imaging analysis page."""
import io
import os
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    app = create_app(db_path=str(tmp_path / "test.db"))
    app.config["TESTING"] = True
    return app.test_client()


def login(client, username="rizwan", password="rizwan123"):
    return client.post("/login", data={"username": username, "password": password},
                       follow_redirects=True)


def png_bytes(size=(80, 80)):
    """A real in-memory PNG with a smooth intensity gradient."""
    img = Image.new("L", size)
    pixels = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[x, y] = (x * 3 + y * 2) % 256
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def post_upload(client, payload, **kwargs):
    return client.post("/analysis/imaging/upload", data=payload,
                       content_type="multipart/form-data", **kwargs)


def test_upload_requires_login(client):
    resp = post_upload(client, {"task": "xray",
                                "image": (io.BytesIO(png_bytes()), "scan.png")})
    assert resp.status_code in (301, 302)


def test_upload_returns_prediction(client):
    login(client)
    resp = post_upload(client, {"task": "xray",
                                "image": (io.BytesIO(png_bytes()), "scan.png")})
    assert resp.status_code == 200
    assert b"Model assessment" in resp.data
    assert b"Confidence" in resp.data
    assert b"Grad-CAM++ overlay" in resp.data
    assert b"Class probabilities" in resp.data


def test_upload_rejects_invalid_file(client):
    login(client)
    resp = post_upload(client, {"task": "xray",
                                "image": (io.BytesIO(b"this is not an image"),
                                          "notes.txt")},
                       follow_redirects=True)
    assert resp.status_code == 200
    assert b"could not be read as an image" in resp.data


def test_upload_role_restricted(client):
    login(client, "ahmad", "ahmad123")
    resp = post_upload(client, {"task": "xray",
                                "image": (io.BytesIO(png_bytes()), "scan.png")},
                       follow_redirects=True)
    assert b"does not have access" in resp.data
