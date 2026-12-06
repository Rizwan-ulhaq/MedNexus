"""Admin edit/delete tests: every record list carries correction and
deletion controls for the admin, and only for the admin."""
import json
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app  # noqa: E402

PATIENT = "Musa Testperson"
DOCTOR = "Khan Testdoctor"


@pytest.fixture()
def env(tmp_path):
    db_path = str(tmp_path / "test.db")
    app = create_app(db_path=db_path)
    app.config["TESTING"] = True
    return app.test_client(), db_path


def login(client, username="rizwan", password="rizwan123"):
    return client.post("/login", data={"username": username,
                                       "password": password},
                       follow_redirects=True)


def add_patient(client, name=PATIENT):
    client.post("/patients/add", data={"name": name, "age": "30",
                                       "sex": "M", "contact": "", "note": ""},
                follow_redirects=True)
    assert name in client.get("/patients").data.decode()


def add_doctor(client, name=DOCTOR):
    client.post("/doctors/add", data={"name": name,
                                      "specialisation": "Cardiology",
                                      "contact": ""}, follow_redirects=True)
    assert name in client.get("/doctors").data.decode()


def id_by_name(db_path, table, name):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT id FROM {table} WHERE name = ?",
                            (name,)).fetchone()[0]
    finally:
        conn.close()


def latest_id(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT MAX(id) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def add_appointment(client, pid, did, when="2027-01-10 09:00",
                    reason="Checkupvisit"):
    client.post("/appointments/add",
                data={"patient_id": pid, "doctor_id": did,
                      "scheduled_at": when, "reason": reason},
                follow_redirects=True)


def insert_analysis(db_path, patient_id=None):
    conn = sqlite3.connect(db_path)
    admin_id = conn.execute("SELECT id FROM users WHERE username = 'rizwan'"
                            ).fetchone()[0]
    conn.execute(
        "INSERT INTO analyses (patient_id, modality, source, model_label,"
        " predicted_class, confidence, probabilities, created_by)"
        " VALUES (?, 'ecg', 'example', 'model v1', 'Normal', 0.9, ?, ?)",
        (patient_id, json.dumps({"Normal": 0.9}), admin_id))
    conn.commit()
    aid = conn.execute("SELECT MAX(id) FROM analyses").fetchone()[0]
    conn.close()
    return aid


def test_admin_sees_edit_delete_icons_on_patients(env):
    client, db_path = env
    login(client)
    add_patient(client)
    pid = id_by_name(db_path, "patients", PATIENT)
    page = client.get("/patients").data.decode()
    assert f"/patients/{pid}/edit" in page
    assert f"/patients/{pid}/delete" in page


def test_non_admin_sees_no_patient_actions(env):
    client, db_path = env
    login(client)
    add_patient(client)
    pid = id_by_name(db_path, "patients", PATIENT)
    client.get("/logout")
    login(client, "khan", "khan123")
    page = client.get("/patients").data.decode()
    assert f"/patients/{pid}/edit" not in page
    assert f"/patients/{pid}/delete" not in page
    resp = client.get(f"/patients/{pid}/edit", follow_redirects=True)
    assert b"does not have access" in resp.data
    resp = client.post(f"/patients/{pid}/delete", follow_redirects=True)
    assert b"does not have access" in resp.data
    assert PATIENT.encode() in client.get("/patients").data


def test_admin_edits_patient(env):
    client, db_path = env
    login(client)
    add_patient(client)
    pid = id_by_name(db_path, "patients", PATIENT)
    resp = client.get(f"/patients/{pid}/edit")
    assert resp.status_code == 200
    assert PATIENT.encode() in resp.data
    client.post(f"/patients/{pid}/edit",
                data={"name": "Musa Khan Testperson", "age": "31",
                      "sex": "M", "contact": "0300", "note": "review"},
                follow_redirects=True)
    page = client.get("/patients").data.decode()
    assert "Musa Khan Testperson" in page and "31" in page
    assert "review" in page


def test_admin_deletes_patient_with_appointments_and_analysis(env):
    client, db_path = env
    login(client)
    add_patient(client)
    add_doctor(client)
    pid = id_by_name(db_path, "patients", PATIENT)
    did = id_by_name(db_path, "doctors", DOCTOR)
    add_appointment(client, pid, did)
    insert_analysis(db_path, patient_id=pid)
    client.post(f"/patients/{pid}/delete", follow_redirects=True)
    assert PATIENT not in client.get("/patients").data.decode()
    # The appointment went with the patient; the analysis stays, unlinked.
    assert b"Checkupvisit" not in client.get("/appointments").data
    assert b"Normal" in client.get("/analyses").data


def test_admin_edits_and_deletes_doctor(env):
    client, db_path = env
    login(client)
    add_doctor(client)
    did = id_by_name(db_path, "doctors", DOCTOR)
    client.post(f"/doctors/{did}/edit",
                data={"name": DOCTOR, "specialisation": "Neurology",
                      "contact": "0900"}, follow_redirects=True)
    assert "Neurology" in client.get("/doctors").data.decode()
    client.post(f"/doctors/{did}/delete", follow_redirects=True)
    page = client.get("/doctors").data.decode()
    assert DOCTOR not in page and "Neurology" not in page


def test_doctor_with_appointments_cannot_be_deleted(env):
    client, db_path = env
    login(client)
    add_patient(client)
    add_doctor(client)
    pid = id_by_name(db_path, "patients", PATIENT)
    did = id_by_name(db_path, "doctors", DOCTOR)
    add_appointment(client, pid, did)
    resp = client.post(f"/doctors/{did}/delete", follow_redirects=True)
    assert b"cannot" in resp.data
    assert b"Doctor record deleted." not in resp.data
    assert DOCTOR in client.get("/doctors").data.decode()


def test_admin_edits_and_deletes_appointment(env):
    client, db_path = env
    login(client)
    add_patient(client)
    add_doctor(client)
    pid = id_by_name(db_path, "patients", PATIENT)
    did = id_by_name(db_path, "doctors", DOCTOR)
    add_appointment(client, pid, did)
    aid = latest_id(db_path, "appointments")
    page = client.get("/appointments").data.decode()
    assert f"/appointments/{aid}/edit" in page
    assert f"/appointments/{aid}/delete" in page
    client.post(f"/appointments/{aid}/edit",
                data={"patient_id": pid, "doctor_id": did,
                      "scheduled_at": "2027-02-11 10:30",
                      "status": "cancelled", "reason": "Movedvisit"},
                follow_redirects=True)
    page = client.get("/appointments").data.decode()
    assert "2027-02-11 10:30" in page and "cancelled" in page
    client.post(f"/appointments/{aid}/delete", follow_redirects=True)
    assert b"Movedvisit" not in client.get("/appointments").data


def test_admin_deletes_analysis_record(env):
    client, db_path = env
    login(client)
    aid = insert_analysis(db_path)
    page = client.get("/analyses").data.decode()
    assert f"/analyses/{aid}/delete" in page
    client.post(f"/analyses/{aid}/delete", follow_redirects=True)
    assert b"No analyses saved yet" in client.get("/analyses").data


def test_sidebar_layout_and_user_box(env):
    client, _ = env
    resp = login(client)
    page = resp.data.decode()
    assert 'class="sidebar"' in page
    assert 'class="sidenav"' in page
    assert "Rizwan (admin)" in page
    # The old horizontal nav is gone from the top bar.
    assert 'class="nav"' not in page


def test_add_patient_form_above_list(env):
    client, _ = env
    login(client)
    page = client.get("/patients").data.decode()
    assert page.index("Add patient") < page.index("<table")
    doctors_page = client.get("/doctors").data.decode()
    assert doctors_page.index("Add doctor") < doctors_page.index("<table")


def register_patient(client, username="fabpatient"):
    return client.post("/register",
                       data={"name": "Fab Patient", "age": "28", "sex": "F",
                             "contact": "", "username": username,
                             "password": "fabpass123"},
                       follow_redirects=True)


def test_floating_assistant_button_for_patients(env):
    client, db_path = env
    resp = register_patient(client)
    assert resp.status_code == 200
    conn = sqlite3.connect(db_path)
    assistant_id = conn.execute(
        "SELECT id FROM users WHERE role = 'assistant'").fetchone()[0]
    conn.close()
    page = client.get("/dashboard").data.decode()
    assert "assistant-fab" in page
    assert f'href="/chat/{assistant_id}"' in page
    # The button opens the assistant thread directly.
    thread = client.get(f"/chat/{assistant_id}")
    assert thread.status_code == 200
    assert b"MedNexus Assistant" in thread.data
    # Inside a conversation the button steps aside.
    assert b"assistant-fab" not in thread.data
    # Other patient pages carry it too.
    assert b"assistant-fab" in client.get("/doctors").data


def test_no_floating_button_for_staff(env):
    client, _ = env
    login(client)
    assert b"assistant-fab" not in client.get("/dashboard").data
    client.get("/logout")
    login(client, "ahmad", "ahmad123")
    assert b"assistant-fab" not in client.get("/dashboard").data


def test_staff_search_finds_patients_doctors_appointments(env):
    client, db_path = env
    login(client)
    add_patient(client)
    add_doctor(client)
    pid = id_by_name(db_path, "patients", PATIENT)
    did = id_by_name(db_path, "doctors", DOCTOR)
    add_appointment(client, pid, did)
    page = client.get("/search", query_string={"q": "Musa"}).data.decode()
    assert PATIENT in page
    page = client.get("/search",
                      query_string={"q": "Cardiology"}).data.decode()
    assert DOCTOR in page
    page = client.get("/search",
                      query_string={"q": "Checkupvisit"}).data.decode()
    assert PATIENT in page and DOCTOR in page
    page = client.get("/search",
                      query_string={"q": "zzz-no-match"}).data.decode()
    assert "No patients match" in page and "No doctors match" in page
    # The search box sits in the top bar for staff.
    assert b"topsearch" in client.get("/dashboard").data


def test_patients_have_no_staff_search(env):
    client, _ = env
    register_patient(client, username="searchpatient")
    assert b"topsearch" not in client.get("/dashboard").data
    resp = client.get("/search", query_string={"q": "Musa"},
                      follow_redirects=True)
    assert b"does not have access" in resp.data


def test_footer_and_collapsible_sidebar_markup(env):
    client, _ = env
    resp = login(client)
    page = resp.data.decode()
    assert 'id="sidebarToggle"' in page
    assert "footer-grid" in page and "Quick links" in page
    assert ("Model outputs support clinician judgement; they do not"
            " replace it.") in page
