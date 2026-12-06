"""Tests for saved analysis records: capture from the analysis pages,
clinician decisions, agreement statistics and patient-facing reports."""
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app  # noqa: E402
from app.db import connect  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    return create_app(db_path=str(tmp_path / "test.db"))


@pytest.fixture()
def client(app):
    app.config["TESTING"] = True
    return app.test_client()


def login(client, username="rizwan", password="rizwan123"):
    return client.post("/login", data={"username": username,
                                       "password": password},
                       follow_redirects=True)


def register_patient(client, username="musa", name="Musa"):
    return client.post("/register", data={
        "name": name, "age": "41", "sex": "M",
        "contact": "musa@mednexus.local", "username": username,
        "password": "musa12345",
    }, follow_redirects=True)


def first_patient_id(app):
    conn = connect(app.config["DB_PATH"])
    try:
        return conn.execute(
            "SELECT id FROM patients ORDER BY id LIMIT 1").fetchone()[0]
    finally:
        conn.close()


def save_ecg_analysis(client, app, patient_id=None):
    """Drive the real flow: open the ECG page, then submit the save form."""
    client.get("/analysis/ecg")
    return client.post("/analyses/save", data={
        "modality": "ecg", "source": "example",
        "patient_id": patient_id or first_patient_id(app),
    }, follow_redirects=True)


def saved_rows(app):
    conn = connect(app.config["DB_PATH"])
    try:
        return conn.execute("SELECT * FROM analyses ORDER BY id").fetchall()
    finally:
        conn.close()


def test_save_requires_clinician_role(client, app):
    register_patient(client)
    resp = client.post("/analyses/save", data={
        "modality": "ecg", "source": "example", "patient_id": 1,
    }, follow_redirects=True)
    assert b"does not have access" in resp.data
    client.get("/logout")
    login(client, "ahmad", "ahmad123")  # reception can view, not save
    resp = client.post("/analyses/save", data={
        "modality": "ecg", "source": "example", "patient_id": 1,
    }, follow_redirects=True)
    assert b"does not have access" in resp.data
    assert saved_rows(app) == []


def test_save_ecg_analysis_to_patient(client, app):
    login(client, "khan", "khan123")
    patient_id = first_patient_id(app)
    resp = save_ecg_analysis(client, app, patient_id)
    assert b"Analysis saved to the patient record" in resp.data
    rows = saved_rows(app)
    assert len(rows) == 1
    row = rows[0]
    assert row["patient_id"] == patient_id
    assert row["modality"] == "ecg"
    assert row["source"] == "example"
    assert row["predicted_class"]  # whatever the model assessed
    assert 0.0 <= row["confidence"] <= 1.0
    assert "ecg_fusion.pt" in row["model_label"]
    assert row["clinician_decision"] is None
    import json
    probs = json.loads(row["probabilities"])
    assert abs(sum(probs.values()) - 1.0) < 0.01
    assert row["figure_path"] and row["figure_path"].startswith("analysis_")


def test_save_with_matching_appointment(client, app):
    login(client)
    conn = connect(app.config["DB_PATH"])
    try:
        appt = conn.execute(
            "SELECT * FROM appointments ORDER BY id LIMIT 1").fetchone()
    finally:
        conn.close()
    client.get("/analysis/ecg")
    resp = client.post("/analyses/save", data={
        "modality": "ecg", "source": "example",
        "patient_id": appt["patient_id"], "appointment_id": appt["id"],
    }, follow_redirects=True)
    assert b"Analysis saved" in resp.data
    assert saved_rows(app)[0]["appointment_id"] == appt["id"]


def test_save_rejects_appointment_of_another_patient(client, app):
    login(client)
    conn = connect(app.config["DB_PATH"])
    try:
        appt = conn.execute(
            "SELECT * FROM appointments ORDER BY id LIMIT 1").fetchone()
        other = conn.execute(
            "SELECT id FROM patients WHERE id != ? ORDER BY id LIMIT 1",
            (appt["patient_id"],)).fetchone()
    finally:
        conn.close()
    client.get("/analysis/ecg")
    resp = client.post("/analyses/save", data={
        "modality": "ecg", "source": "example",
        "patient_id": other["id"], "appointment_id": appt["id"],
    }, follow_redirects=True)
    assert b"does not belong to the chosen patient" in resp.data
    assert saved_rows(app) == []


def test_decision_permissions_and_recording(client, app):
    login(client, "khan", "khan123")
    save_ecg_analysis(client, app)
    analysis_id = saved_rows(app)[0]["id"]
    # Reception may view the record but may not decide.
    client.get("/logout")
    login(client, "ahmad", "ahmad123")
    resp = client.get(f"/analyses/{analysis_id}")
    assert resp.status_code == 200
    resp = client.post(f"/analyses/{analysis_id}/decide", data={
        "decision": "agree",
    }, follow_redirects=True)
    assert b"does not have access" in resp.data
    assert saved_rows(app)[0]["clinician_decision"] is None
    # A doctor records the decision, with a note.
    client.get("/logout")
    login(client, "khan", "khan123")
    resp = client.post(f"/analyses/{analysis_id}/decide", data={
        "decision": "agree", "note": "Consistent with the recorded category.",
    }, follow_redirects=True)
    assert b"Decision recorded" in resp.data
    row = saved_rows(app)[0]
    assert row["clinician_decision"] == "agree"
    assert row["clinician_note"] == "Consistent with the recorded category."
    assert row["decided_by"] is not None
    assert row["decided_at"] is not None
    # A second decision is refused.
    resp = client.post(f"/analyses/{analysis_id}/decide", data={
        "decision": "disagree",
    }, follow_redirects=True)
    assert b"already been recorded" in resp.data
    assert saved_rows(app)[0]["clinician_decision"] == "agree"


def test_agreement_statistics(client, app):
    login(client, "khan", "khan123")
    save_ecg_analysis(client, app)
    save_ecg_analysis(client, app)
    save_ecg_analysis(client, app)
    ids = [row["id"] for row in saved_rows(app)]
    client.post(f"/analyses/{ids[0]}/decide", data={"decision": "agree"})
    client.post(f"/analyses/{ids[1]}/decide", data={"decision": "agree"})
    client.post(f"/analyses/{ids[2]}/decide", data={"decision": "disagree"})
    resp = client.get("/analyses")
    assert resp.status_code == 200
    # Three decided, two agreed -> 66.7% for the ECG modality.
    assert b"66.7%" in resp.data
    assert b"ECG" in resp.data


def test_patient_sees_only_own_reports(client, app):
    # A patient registers; staff save one analysis to the patient's own
    # record and one to a different patient.
    register_patient(client)
    conn = connect(app.config["DB_PATH"])
    try:
        own = conn.execute(
            "SELECT id FROM patients WHERE user_id IS NOT NULL").fetchone()
        other = conn.execute(
            "SELECT id FROM patients WHERE user_id IS NULL"
            " ORDER BY id LIMIT 1").fetchone()
    finally:
        conn.close()
    client.get("/logout")
    login(client, "khan", "khan123")
    save_ecg_analysis(client, app, own["id"])
    save_ecg_analysis(client, app, other["id"])
    rows = saved_rows(app)
    own_id = rows[0]["id"]
    other_id = rows[1]["id"]
    client.get("/logout")
    login(client, "musa", "musa12345")
    resp = client.get("/my/reports")
    assert resp.status_code == 200
    assert b"ECG" in resp.data
    resp = client.get(f"/my/reports/{own_id}")
    assert resp.status_code == 200
    assert b"Model assessment" in resp.data
    assert b"clinical decision support" in resp.data
    resp = client.get(f"/my/reports/{other_id}", follow_redirects=True)
    assert b"not available" in resp.data
    # Patients cannot open the staff records pages either.
    resp = client.get("/analyses", follow_redirects=True)
    assert b"does not have access" in resp.data


def test_analyses_table_migration_on_shipped_db(tmp_path):
    shipped = os.path.normpath(os.path.join(
        os.path.dirname(__file__), "..", "instance", "mednexus.db"))
    if not os.path.exists(shipped):
        pytest.skip("shipped instance database not present")
    target = tmp_path / "shipped_copy.db"
    shutil.copyfile(shipped, target)
    before = connect(str(target))
    try:
        n_patients = before.execute(
            "SELECT COUNT(*) FROM patients").fetchone()[0]
        usernames_before = {row[0] for row in before.execute(
            "SELECT username FROM users")}
    finally:
        before.close()
    migrated = create_app(db_path=str(target))
    conn = connect(migrated.config["DB_PATH"])
    try:
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert "analyses" in tables
        # Pre-existing records are intact. (Startup may add the automated
        # assistant account, so the user count can grow by that one row.)
        assert conn.execute(
            "SELECT COUNT(*) FROM patients").fetchone()[0] == n_patients
        usernames_after = {row[0] for row in conn.execute(
            "SELECT username FROM users")}
        assert usernames_before <= usernames_after
    finally:
        conn.close()
