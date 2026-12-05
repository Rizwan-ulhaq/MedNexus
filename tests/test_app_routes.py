"""Route tests for the web platform using a temporary database."""
import os
import sys

import pytest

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


def test_login_page_loads(client):
    resp = client.get("/login")
    assert resp.status_code == 200
    assert b"Sign in" in resp.data


def test_unauthenticated_redirect(client):
    resp = client.get("/dashboard")
    assert resp.status_code in (301, 302)


def test_bad_login_rejected(client):
    resp = client.post("/login", data={"username": "rizwan", "password": "wrong"})
    assert b"Invalid username or password" in resp.data


def test_dashboard_after_login(client):
    resp = login(client)
    assert resp.status_code == 200
    assert b"dashboard" in resp.data.lower()
    assert b"Patients" in resp.data


def test_core_pages_after_login(client):
    login(client)
    for path in ("/patients", "/doctors", "/appointments",
                 "/analysis/ecg", "/analysis/imaging"):
        resp = client.get(path)
        assert resp.status_code == 200, path


def test_reception_cannot_open_analysis(client):
    login(client, "ahmad", "ahmad123")
    resp = client.get("/analysis/ecg", follow_redirects=True)
    assert b"does not have access" in resp.data


def test_add_patient_flow(client):
    login(client)
    resp = client.post("/patients/add", data={
        "name": "Mosa", "age": "45", "sex": "F",
        "contact": "mosa.new@mednexus.local", "note": "New record",
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b"Patient record added" in resp.data
    assert b"Mosa" in resp.data


def test_add_doctor_requires_login(client):
    resp = client.post("/doctors/add", data={
        "name": "Ahmed", "specialisation": "Neurology",
    })
    assert resp.status_code in (301, 302)
    assert "/login" in resp.headers["Location"]


def test_add_doctor_refused_for_other_roles(client):
    for username, password in (("ahmad", "ahmad123"), ("khan", "khan123")):
        login(client, username, password)
        resp = client.post("/doctors/add", data={
            "name": "Ahmed", "specialisation": "Neurology",
        }, follow_redirects=True)
        assert b"does not have access" in resp.data
        client.get("/logout")
    login(client)
    resp = client.get("/doctors")
    assert b"Ahmed" not in resp.data


def test_add_doctor_flow(client):
    login(client)
    resp = client.get("/doctors")
    assert b"Add doctor" in resp.data
    resp = client.post("/doctors/add", data={
        "name": "Ahmed", "specialisation": "Neurology",
        "contact": "ahmed@mednexus.local",
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b"Doctor record added" in resp.data
    assert b"Ahmed" in resp.data
    assert b"Neurology" in resp.data


def test_add_doctor_form_hidden_from_reception(client):
    login(client, "ahmad", "ahmad123")
    resp = client.get("/doctors")
    assert resp.status_code == 200
    assert b"Add doctor" not in resp.data


def test_login_username_uppercase(client):
    resp = login(client, "RIZWAN", "rizwan123")
    assert resp.status_code == 200
    assert b"dashboard" in resp.data.lower()
    assert b"Patients" in resp.data


def test_login_username_mixed_case_with_spaces(client):
    resp = login(client, " Rizwan ", "rizwan123")
    assert resp.status_code == 200
    assert b"dashboard" in resp.data.lower()
    assert b"Patients" in resp.data


def test_login_password_remains_case_sensitive(client):
    resp = client.post("/login", data={"username": "rizwan",
                                       "password": "RIZWAN123"})
    assert b"Invalid username or password" in resp.data
