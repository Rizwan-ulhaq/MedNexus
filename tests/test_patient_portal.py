"""Tests for the patient self-service flow: registration, patient home,
doctors directory, self-booking with clash rules, and chat audience."""
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app  # noqa: E402
from app.db import connect  # noqa: E402

FUTURE = "2027-03-10T09:30"
FUTURE_TEXT = "2027-03-10 09:30"
PAST = "2020-01-01T09:00"


@pytest.fixture()
def env(tmp_path):
    db_path = str(tmp_path / "test.db")
    app = create_app(db_path=db_path)
    app.config["TESTING"] = True
    return app.test_client(), db_path


def register(client, name="Musa", username="MusaP", password="musa123",
             age="30", sex="M", contact="musa@mednexus.local"):
    return client.post("/register", data={
        "name": name, "age": age, "sex": sex, "contact": contact,
        "username": username, "password": password,
    }, follow_redirects=True)


def login(client, username, password):
    return client.post("/login", data={"username": username,
                                       "password": password},
                       follow_redirects=True)


def query(db_path, sql, params=()):
    conn = connect(db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def doctor_id(db_path, name="Khan"):
    return query(db_path, "SELECT id FROM doctors WHERE name = ?",
                 (name,))[0][0]


def user_id(db_path, username):
    return query(db_path, "SELECT id FROM users WHERE username = ?",
                 (username,))[0][0]


# --- Registration ---------------------------------------------------------

def test_registration_creates_linked_account_and_logs_in(env):
    client, db_path = env
    resp = register(client)
    assert resp.status_code == 200
    assert b"Welcome, Musa" in resp.data
    users = query(db_path,
                  "SELECT * FROM users WHERE username = 'musap'")
    assert len(users) == 1
    assert users[0]["role"] == "patient"
    assert users[0]["display_name"] == "Musa"
    patients = query(db_path,
                     "SELECT * FROM patients WHERE user_id = ?",
                     (users[0]["id"],))
    assert len(patients) == 1
    assert patients[0]["name"] == "Musa"
    assert patients[0]["age"] == 30


def test_registration_rejects_duplicate_username_any_case(env):
    client, db_path = env
    register(client)
    client.get("/logout")
    resp = register(client, name="Ahmed", username="MUSAP")
    assert b"already taken" in resp.data
    rows = query(db_path,
                 "SELECT * FROM users WHERE username = 'musap' COLLATE NOCASE")
    assert len(rows) == 1


def test_login_page_links_to_registration(env):
    client, _ = env
    resp = client.get("/login")
    assert b"Create an account" in resp.data
    resp = client.get("/register")
    assert resp.status_code == 200
    assert b"message the clinic team" in resp.data


# --- Access control ---------------------------------------------------------

def test_patient_refused_staff_pages(env):
    client, _ = env
    register(client)
    for path in ("/patients", "/appointments", "/analysis/ecg",
                 "/analysis/imaging", "/analysis/ecg/report",
                 "/analysis/imaging/report"):
        resp = client.get(path, follow_redirects=True)
        assert b"does not have access" in resp.data, path
    resp = client.post("/patients/add", data={
        "name": "Mosa", "age": "40", "sex": "F",
    }, follow_redirects=True)
    assert b"does not have access" in resp.data
    resp = client.post("/doctors/add", data={
        "name": "Ahmed", "specialisation": "Neurology",
    }, follow_redirects=True)
    assert b"does not have access" in resp.data


def test_patient_home_has_no_staff_counts(env):
    client, _ = env
    register(client)
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    assert b"Your upcoming appointments" in resp.data
    assert b"stat-num" not in resp.data
    # Patient navigation only: no staff links.
    assert b"My Appointments" in resp.data
    assert b">Patients<" not in resp.data
    assert b">Appointments<" not in resp.data


def test_staff_cannot_use_patient_booking(env):
    client, _ = env
    login(client, "khan", "khan123")
    resp = client.get("/book", follow_redirects=True)
    assert b"does not have access" in resp.data
    resp = client.get("/my/appointments", follow_redirects=True)
    assert b"does not have access" in resp.data


# --- Doctors directory ------------------------------------------------------

def test_patient_doctors_directory(env):
    client, db_path = env
    register(client)
    resp = client.get("/doctors")
    assert resp.status_code == 200
    assert b"Cardiology" in resp.data
    assert b"Book appointment" in resp.data
    assert b"Message the clinic team" in resp.data
    assert b"Add doctor" not in resp.data


# --- Booking ----------------------------------------------------------------

def book(client, doc_id, when=FUTURE, reason="Check-up"):
    return client.post("/book", data={
        "doctor_id": str(doc_id), "scheduled_at": when, "reason": reason,
    }, follow_redirects=True)


def test_patient_books_and_appointment_is_theirs(env):
    client, db_path = env
    register(client)
    doc = doctor_id(db_path)
    resp = book(client, doc)
    assert b"Appointment booked" in resp.data
    patient = query(db_path, "SELECT * FROM patients WHERE user_id = ?",
                    (user_id(db_path, "musap"),))[0]
    appts = query(db_path,
                  "SELECT * FROM appointments WHERE patient_id = ?",
                  (patient["id"],))
    assert len(appts) == 1
    assert appts[0]["doctor_id"] == doc
    assert appts[0]["scheduled_at"] == FUTURE_TEXT
    assert appts[0]["status"] == "Scheduled"
    resp = client.get("/my/appointments")
    assert b"Khan" in resp.data
    assert FUTURE_TEXT.encode() in resp.data
    resp = client.get("/dashboard")
    assert FUTURE_TEXT.encode() in resp.data


def test_booking_page_shows_doctors_booked_times(env):
    client, db_path = env
    register(client)
    doc = doctor_id(db_path)
    book(client, doc)
    resp = client.get(f"/book?doctor_id={doc}")
    assert resp.status_code == 200
    assert FUTURE_TEXT.encode() in resp.data


def test_booking_clash_rejected(env):
    client, db_path = env
    register(client)
    doc = doctor_id(db_path)
    book(client, doc)
    resp = book(client, doc, reason="Second visit")
    assert b"is not available at that time" in resp.data
    appts = query(db_path,
                  "SELECT * FROM appointments WHERE doctor_id = ?", (doc,))
    mine = [a for a in appts if a["scheduled_at"] == FUTURE_TEXT]
    assert len(mine) == 1


def test_booking_past_time_rejected(env):
    client, db_path = env
    register(client)
    doc = doctor_id(db_path)
    resp = book(client, doc, when=PAST)
    assert b"time in the future" in resp.data
    appts = query(db_path,
                  "SELECT * FROM appointments WHERE scheduled_at LIKE '2020%'")
    assert appts == []


def test_booking_unknown_doctor_rejected(env):
    client, db_path = env
    register(client)
    resp = book(client, 9999)
    assert b"Please choose a doctor" in resp.data


def test_patient_cancels_own_appointment(env):
    client, db_path = env
    register(client)
    doc = doctor_id(db_path)
    book(client, doc)
    appt = query(db_path, "SELECT * FROM appointments"
                          " WHERE scheduled_at = ?", (FUTURE_TEXT,))[0]
    resp = client.post(f"/my/appointments/{appt['id']}/cancel",
                       follow_redirects=True)
    assert b"Appointment cancelled" in resp.data
    row = query(db_path, "SELECT status FROM appointments WHERE id = ?",
                (appt["id"],))[0]
    assert row["status"] == "Cancelled"
    # The freed slot can be booked again.
    resp = book(client, doc)
    assert b"Appointment booked" in resp.data


def test_patient_cannot_cancel_another_patients_appointment(env):
    client, db_path = env
    register(client)
    doc = doctor_id(db_path)
    book(client, doc)
    appt = query(db_path, "SELECT * FROM appointments"
                          " WHERE scheduled_at = ?", (FUTURE_TEXT,))[0]
    client.get("/logout")
    register(client, name="Ahmed", username="ahmedp", password="ahmed123")
    resp = client.post(f"/my/appointments/{appt['id']}/cancel",
                       follow_redirects=True)
    assert b"not available" in resp.data
    row = query(db_path, "SELECT status FROM appointments WHERE id = ?",
                (appt["id"],))[0]
    assert row["status"] == "Scheduled"
    resp = client.get("/my/appointments")
    assert FUTURE_TEXT.encode() not in resp.data


# --- Chat audience ----------------------------------------------------------

def test_patient_chat_list_shows_team_only(env):
    client, db_path = env
    register(client)
    client.get("/logout")
    register(client, name="Ahmed", username="ahmedp", password="ahmed123")
    client.get("/logout")
    login(client, "musap", "musa123")
    resp = client.get("/chat")
    assert resp.status_code == 200
    assert b"Khan" in resp.data       # doctor
    assert b"Rizwan" in resp.data     # admin
    assert b"Ahmad" in resp.data      # reception
    assert b"Ahmed" not in resp.data  # the other patient


def test_patient_cannot_open_thread_with_another_patient(env):
    client, db_path = env
    register(client)
    client.get("/logout")
    register(client, name="Ahmed", username="ahmedp", password="ahmed123")
    other = user_id(db_path, "musap")
    resp = client.get(f"/chat/{other}", follow_redirects=True)
    assert b"not available" in resp.data


def test_doctor_can_reply_to_patient(env):
    client, db_path = env
    register(client)
    khan = user_id(db_path, "khan")
    me = user_id(db_path, "musap")
    resp = client.post(f"/chat/{khan}",
                       data={"body": "Is Dr Khan available on Friday?"},
                       follow_redirects=True)
    assert b"Is Dr Khan available on Friday?" in resp.data
    client.get("/logout")
    login(client, "khan", "khan123")
    resp = client.get("/chat")
    assert b"Musa" in resp.data
    assert b"1 unread" in resp.data
    resp = client.post(f"/chat/{me}",
                       data={"body": "Yes, Friday morning is fine."},
                       follow_redirects=True)
    assert b"Yes, Friday morning is fine." in resp.data
    client.get("/logout")
    login(client, "musap", "musa123")
    resp = client.get(f"/chat/{khan}")
    assert b"Yes, Friday morning is fine." in resp.data


# --- Migration --------------------------------------------------------------

def test_migration_adds_user_id_to_shipped_database(tmp_path):
    source = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "instance", "mednexus.db"))
    target = str(tmp_path / "existing.db")
    shutil.copy(source, target)
    before = query(target, "SELECT COUNT(*) AS n FROM patients")[0]["n"]
    app = create_app(db_path=target)
    app.config["TESTING"] = True
    columns = [row["name"] for row in
               query(target, "PRAGMA table_info(patients)")]
    assert "user_id" in columns
    after = query(target, "SELECT COUNT(*) AS n FROM patients")[0]["n"]
    assert after == before
