"""Tests for staff chat and analysis report generation."""
import io
import os
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app, inference  # noqa: E402
from app.db import connect  # noqa: E402

CLOSING_LINE = b"Model outputs support clinician judgement; they do not replace it."


@pytest.fixture()
def env(tmp_path):
    db_path = str(tmp_path / "test.db")
    app = create_app(db_path=db_path)
    app.config["TESTING"] = True
    return app.test_client(), db_path


def login(client, username="rizwan", password="rizwan123"):
    return client.post("/login", data={"username": username, "password": password},
                       follow_redirects=True)


def user_id(db_path, username):
    conn = connect(db_path)
    try:
        return conn.execute("SELECT id FROM users WHERE username = ?",
                            (username,)).fetchone()[0]
    finally:
        conn.close()


def message_count(db_path):
    conn = connect(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    finally:
        conn.close()


def png_bytes(size=(80, 80)):
    img = Image.new("L", size)
    pixels = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            pixels[x, y] = (x * 3 + y * 2) % 256
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


# --- Chat -----------------------------------------------------------------

def test_chat_requires_login(env):
    client, db_path = env
    khan = user_id(db_path, "khan")
    assert client.get("/chat").status_code in (301, 302)
    assert client.get(f"/chat/{khan}").status_code in (301, 302)
    resp = client.post(f"/chat/{khan}", data={"body": "Hello"})
    assert resp.status_code in (301, 302)
    assert message_count(db_path) == 0


def test_chat_send_and_visible_to_both_users(env):
    client, db_path = env
    khan = user_id(db_path, "khan")
    rizwan = user_id(db_path, "rizwan")
    login(client)
    resp = client.post(f"/chat/{khan}",
                       data={"body": "Please review the ECG analysis."},
                       follow_redirects=True)
    assert resp.status_code == 200
    assert b"Please review the ECG analysis." in resp.data
    assert message_count(db_path) == 1
    client.get("/logout")
    login(client, "khan", "khan123")
    resp = client.get("/chat")
    assert b"Rizwan" in resp.data
    assert b"Please review the ECG analysis." in resp.data
    resp = client.get(f"/chat/{rizwan}")
    assert resp.status_code == 200
    assert b"Please review the ECG analysis." in resp.data


def test_chat_unread_count_and_clearing(env):
    client, db_path = env
    khan = user_id(db_path, "khan")
    login(client)
    client.post(f"/chat/{khan}", data={"body": "First note"})
    client.post(f"/chat/{khan}", data={"body": "Second note"})
    client.get("/logout")
    login(client, "khan", "khan123")
    resp = client.get("/chat")
    assert b"2 unread" in resp.data
    assert b'<span class="badge">2</span>' in resp.data  # navigation badge
    resp = client.get(f"/chat/{user_id(db_path, 'rizwan')}",
                      follow_redirects=True)
    assert b"First note" in resp.data
    resp = client.get("/chat")
    assert b"unread" not in resp.data
    assert b'class="badge"' not in resp.data


def test_chat_empty_message_rejected(env):
    client, db_path = env
    khan = user_id(db_path, "khan")
    login(client)
    resp = client.post(f"/chat/{khan}", data={"body": "   "},
                       follow_redirects=True)
    assert b"Please write a message before sending" in resp.data
    assert message_count(db_path) == 0


def test_chat_unknown_conversation_redirects(env):
    client, _ = env
    login(client)
    resp = client.get("/chat/9999", follow_redirects=True)
    assert b"not available" in resp.data


# --- Reports --------------------------------------------------------------

def test_ecg_report_for_doctor(env):
    client, _ = env
    login(client, "khan", "khan123")
    resp = client.get("/analysis/ecg/report")
    assert resp.status_code == 200
    expected = inference.ecg_analysis()
    assert expected["predicted_class"].encode() in resp.data
    assert b"ECG analysis report" in resp.data
    assert b"Khan (doctor)" in resp.data
    assert CLOSING_LINE in resp.data
    assert b"window.print" in resp.data


def test_imaging_report_for_admin(env):
    client, _ = env
    login(client)
    resp = client.get("/analysis/imaging/report?task=xray&index=0")
    assert resp.status_code == 200
    expected = inference.imaging_analysis("xray", 0)
    assert expected["predicted_class"].encode() in resp.data
    assert b"Imaging analysis report" in resp.data
    assert b"Grad-CAM++ overlay" in resp.data
    assert CLOSING_LINE in resp.data


def test_reports_allowed_for_reception(env):
    client, _ = env
    login(client, "ahmad", "ahmad123")
    resp = client.get("/analysis/ecg/report")
    assert resp.status_code == 200
    expected = inference.ecg_analysis()
    assert expected["predicted_class"].encode() in resp.data
    assert b"ECG analysis report" in resp.data
    assert b"Ahmad (reception)" in resp.data
    assert CLOSING_LINE in resp.data
    resp = client.get("/analysis/imaging/report?task=xray&index=0")
    assert resp.status_code == 200
    expected = inference.imaging_analysis("xray", 0)
    assert expected["predicted_class"].encode() in resp.data
    assert b"Imaging analysis report" in resp.data
    assert CLOSING_LINE in resp.data
    # The upload report passes the role check for reception too; with no
    # upload in this session it redirects to the imaging page instead of
    # being refused back to the dashboard.
    resp = client.get("/analysis/imaging/report/upload")
    assert resp.status_code in (301, 302)
    assert "/analysis/imaging" in resp.headers["Location"]
    assert "/dashboard" not in resp.headers["Location"]


def test_reception_still_refused_analysis_pages(env):
    client, _ = env
    login(client, "ahmad", "ahmad123")
    for path in ("/analysis/ecg", "/analysis/imaging"):
        resp = client.get(path, follow_redirects=True)
        assert b"does not have access" in resp.data, path


def test_dashboard_reports_section_for_staff_roles(env):
    client, _ = env
    for username, password in (("ahmad", "ahmad123"), ("rizwan", "rizwan123"),
                               ("khan", "khan123")):
        login(client, username, password)
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert b"Reports" in resp.data
        assert b"/analysis/ecg/report" in resp.data
        assert b"/analysis/imaging/report?task=xray" in resp.data
        assert b"/analysis/imaging/report?task=ct" in resp.data
        assert b"/analysis/imaging/report?task=mri" in resp.data
        assert b"/analysis/imaging/report?task=mra" in resp.data
        # The upload report depends on the visitor's own upload session and
        # is not linked from the dashboard.
        assert b"/analysis/imaging/report/upload" not in resp.data
        client.get("/logout")


def register_patient(client):
    return client.post("/register", data={
        "name": "Musa", "age": "30", "sex": "M",
        "contact": "musa@mednexus.local", "username": "MusaP",
        "password": "musa-pass-123",
    }, follow_redirects=True)


def test_reports_refused_for_patient(env):
    client, _ = env
    register_patient(client)
    for path in ("/analysis/ecg/report", "/analysis/imaging/report",
                 "/analysis/imaging/report/upload"):
        resp = client.get(path, follow_redirects=True)
        assert b"does not have access" in resp.data, path
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    # The staff Reports section must not appear. (The patient nav does
    # carry the patient's own "My Reports" link — a separate feature —
    # so the check targets the staff section's wording and links.)
    assert b"Formatted reports for the stored ECG record" not in resp.data
    assert b"/analysis/ecg/report" not in resp.data
    assert b"/analysis/imaging/report" not in resp.data


def test_upload_report_after_upload(env):
    client, _ = env
    login(client)
    resp = client.post("/analysis/imaging/upload",
                       data={"task": "xray",
                             "image": (io.BytesIO(png_bytes()), "scan.png")},
                       content_type="multipart/form-data")
    assert resp.status_code == 200
    assert b"Generate report" in resp.data
    resp = client.get("/analysis/imaging/report/upload")
    assert resp.status_code == 200
    assert b"Imaging analysis report" in resp.data
    assert b"Uploaded image" in resp.data
    assert CLOSING_LINE in resp.data


def test_upload_report_without_upload_redirects(env):
    client, _ = env
    login(client)
    resp = client.get("/analysis/imaging/report/upload",
                      follow_redirects=True)
    assert b"No uploaded image has been analysed" in resp.data
