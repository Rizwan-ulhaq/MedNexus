"""SQLite storage for the operations layer: users, patients, doctors
and appointments. Uses the standard library sqlite3 module."""
from __future__ import annotations

import os
import secrets
import sqlite3

from werkzeug.security import generate_password_hash

from .assistant import ASSISTANT_DISPLAY_NAME, ASSISTANT_USERNAME

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    display_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    age INTEGER NOT NULL,
    sex TEXT NOT NULL,
    contact TEXT,
    note TEXT,
    user_id INTEGER REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS doctors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    specialisation TEXT NOT NULL,
    contact TEXT
);
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES patients(id),
    doctor_id INTEGER NOT NULL REFERENCES doctors(id),
    scheduled_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'scheduled',
    reason TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sender_id INTEGER NOT NULL REFERENCES users(id),
    recipient_id INTEGER NOT NULL REFERENCES users(id),
    body TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    read_at TEXT
);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER REFERENCES patients(id),
    appointment_id INTEGER REFERENCES appointments(id),
    modality TEXT NOT NULL,
    source TEXT NOT NULL,
    model_label TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    uncertainty REAL,
    probabilities TEXT NOT NULL,
    figure_path TEXT,
    input_path TEXT,
    detail TEXT,
    created_by INTEGER NOT NULL REFERENCES users(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    clinician_decision TEXT,
    clinician_note TEXT,
    decided_by INTEGER REFERENCES users(id),
    decided_at TEXT
);
"""

SEED_USERS = [
    ("rizwan", "rizwan123", "admin", "Rizwan"),
    ("khan", "khan123", "doctor", "Khan"),
    ("ahmad", "ahmad123", "reception", "Ahmad"),
    ("mosa", "mosa123", "doctor", "Mosa"),
]

SEED_DOCTORS = [
    ("Khan", "Cardiology", "khan@mednexus.local"),
    ("Mosa", "Radiology", "mosa@mednexus.local"),
    ("Rizwan", "Internal Medicine", "rizwan@mednexus.local"),
]

SEED_PATIENTS = [
    ("Ahmad", 54, "M", "ahmad@mednexus.local", "Follow-up ECG review"),
    ("Mosa", 47, "F", "mosa.p@mednexus.local", "Chest imaging requested"),
    ("Khan", 63, "M", "khan.p@mednexus.local", "Blood pressure monitoring"),
    ("Rizwan", 38, "M", "rizwan.p@mednexus.local", "Routine check-up"),
    ("Ahmad", 71, "M", "ahmad.s@mednexus.local", "Post-treatment review"),
]

SEED_APPOINTMENTS = [
    (1, 1, "2026-01-12 09:30", "scheduled", "ECG analysis review"),
    (2, 2, "2026-01-12 10:15", "scheduled", "Imaging results discussion"),
    (3, 1, "2026-01-13 11:00", "completed", "Routine consultation"),
    (4, 3, "2026-01-14 08:45", "scheduled", "Annual examination"),
]


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply column additions that CREATE TABLE IF NOT EXISTS cannot make
    on a database created by an earlier version of the schema."""
    patient_columns = [row["name"] for row in
                       conn.execute("PRAGMA table_info(patients)")]
    if "user_id" not in patient_columns:
        # Links a patient record to the user account the patient signs in
        # with; records created by staff keep NULL.
        conn.execute(
            "ALTER TABLE patients ADD COLUMN user_id INTEGER REFERENCES users(id)")
        conn.commit()


def _ensure_assistant(conn: sqlite3.Connection) -> None:
    """Create the automated assistant account if it is missing.

    Runs on every startup so existing databases gain the account too. The
    stored password is a hash of a random token that is never recorded,
    and sign-in refuses the assistant role outright, so the account can
    never be signed in to — it only sends automated chat replies.
    """
    row = conn.execute(
        "SELECT id FROM users WHERE username = ?",
        (ASSISTANT_USERNAME,)).fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, display_name)"
            " VALUES (?, ?, 'assistant', ?)",
            (ASSISTANT_USERNAME,
             generate_password_hash(secrets.token_hex(32)),
             ASSISTANT_DISPLAY_NAME))
        conn.commit()


def init_db(db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        _migrate(conn)
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0:
            for username, password, role, display in SEED_USERS:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, display_name)"
                    " VALUES (?, ?, ?, ?)",
                    (username, generate_password_hash(password), role, display),
                )
            conn.executemany(
                "INSERT INTO doctors (name, specialisation, contact) VALUES (?, ?, ?)",
                SEED_DOCTORS,
            )
            conn.executemany(
                "INSERT INTO patients (name, age, sex, contact, note) VALUES (?, ?, ?, ?, ?)",
                SEED_PATIENTS,
            )
            conn.executemany(
                "INSERT INTO appointments (patient_id, doctor_id, scheduled_at, status, reason)"
                " VALUES (?, ?, ?, ?, ?)",
                SEED_APPOINTMENTS,
            )
            conn.commit()
        _ensure_assistant(conn)
    finally:
        conn.close()
