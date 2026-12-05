"""Tests for the built-in automated assistant in the patient chat."""
import os
import sys

import pytest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app  # noqa: E402
from app.db import connect  # noqa: E402

FUTURE = "2027-03-10T09:30"
FUTURE_TEXT = "2027-03-10 09:30"
OTHER_FUTURE = "2027-03-11 10:00"


@pytest.fixture()
def env(tmp_path):
    db_path = str(tmp_path / "test.db")
    app = create_app(db_path=db_path)
    app.config["TESTING"] = True
    return app.test_client(), db_path


def register(client, name="Musa", username="MusaP", password="musa123"):
    return client.post("/register", data={
        "name": name, "age": "30", "sex": "M", "contact": "musa@mednexus.local",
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


def user_id(db_path, username):
    return query(db_path, "SELECT id FROM users WHERE username = ?",
                 (username,))[0][0]


def assistant_id(db_path):
    return user_id(db_path, "assistant")


def ask(client, db_path, message):
    return client.post(f"/chat/{assistant_id(db_path)}",
                       data={"body": message}, follow_redirects=True)


def thread_bodies(db_path, user_a, user_b):
    rows = query(db_path,
                 "SELECT body FROM messages"
                 " WHERE (sender_id = ? AND recipient_id = ?)"
                 " OR (sender_id = ? AND recipient_id = ?)"
                 " ORDER BY id", (user_a, user_b, user_b, user_a))
    return [row["body"] for row in rows]


def book_khan(client, db_path, when=FUTURE):
    doc = query(db_path, "SELECT id FROM doctors WHERE name = 'Khan'")[0][0]
    return client.post("/book", data={
        "doctor_id": str(doc), "scheduled_at": when, "reason": "Check-up",
    }, follow_redirects=True)


# --- Account seeding and sign-in -------------------------------------------

def test_assistant_is_seeded_and_cannot_sign_in(env):
    client, db_path = env
    rows = query(db_path, "SELECT * FROM users WHERE username = 'assistant'")
    assert len(rows) == 1
    assert rows[0]["role"] == "assistant"
    assert rows[0]["display_name"] == "MedNexus Assistant"
    resp = login(client, "assistant", "assistant123")
    assert b"Invalid username or password" in resp.data
    resp = login(client, "assistant", "whatever-else")
    assert b"Invalid username or password" in resp.data


def test_assistant_seeding_is_idempotent(env):
    client, db_path = env
    create_app(db_path=db_path)
    create_app(db_path=db_path)
    rows = query(db_path, "SELECT * FROM users WHERE username = 'assistant'")
    assert len(rows) == 1


# --- Placement in chat lists ------------------------------------------------

def test_assistant_heads_patient_chat_list_with_label(env):
    client, db_path = env
    register(client)
    resp = client.get("/chat")
    assert resp.status_code == 200
    assert b"MedNexus Assistant" in resp.data
    assert b"Automated" in resp.data
    assert b"instant replies" in resp.data
    assert resp.data.index(b"MedNexus Assistant") < resp.data.index(b">Khan<")


def test_staff_chat_lists_exclude_assistant_and_thread_blocked(env):
    client, db_path = env
    login(client, "khan", "khan123")
    resp = client.get("/chat")
    assert b"MedNexus Assistant" not in resp.data
    resp = client.get(f"/chat/{assistant_id(db_path)}",
                      follow_redirects=True)
    assert b"not available" in resp.data
    client.get("/logout")
    login(client, "rizwan", "rizwan123")
    resp = client.get("/chat")
    assert b"MedNexus Assistant" not in resp.data


# --- Instant replies ---------------------------------------------------------

def test_greeting_reply_lists_what_it_can_do(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path, "Hello")
    assert b"Hello Musa" in resp.data
    assert b"I can help you with" in resp.data
    assert b"clinic team" in resp.data


def test_doctors_question_lists_seeded_doctors(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path, "Which doctors do you have?")
    assert b"Khan" in resp.data
    assert b"Cardiology" in resp.data
    bodies = thread_bodies(db_path, user_id(db_path, "musap"),
                           assistant_id(db_path))
    assert len(bodies) == 2
    assert "Cardiology" in bodies[1]


def test_availability_mentions_booked_time(env):
    client, db_path = env
    register(client)
    book_khan(client, db_path)
    resp = ask(client, db_path, "When is Dr Khan available?")
    assert b"2027-03-10" in resp.data
    assert b"09:30" in resp.data
    assert b"Book appointment" in resp.data


def test_specific_time_free_then_taken(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path,
               f"Is Dr Khan free on {OTHER_FUTURE.replace('T', ' ')}?")
    assert b"is free on" in resp.data
    assert b"Book appointment" in resp.data
    # The assistant must not create the booking itself.
    appts = query(db_path, "SELECT * FROM appointments"
                           " WHERE scheduled_at = '2027-03-11 10:00'")
    assert appts == []
    book_khan(client, db_path)
    resp = ask(client, db_path,
               f"Is Dr Khan free on {FUTURE_TEXT}?")
    assert b"not available" in resp.data


def test_my_appointments_reply_lists_booking(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path, "What are my appointments?")
    assert b"no upcoming appointments" in resp.data
    book_khan(client, db_path)
    resp = ask(client, db_path, "What are my appointments?")
    assert b"Khan" in resp.data
    assert b"2027-03-10" in resp.data
    assert b"Scheduled" in resp.data


def test_symptom_message_gets_safe_reply(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path,
               "I have a fever and chest pain, what medicine should I take?")
    assert b"cannot give medical advice" in resp.data
    assert b"immediate" in resp.data
    assert b"book an appointment" in resp.data
    bodies = thread_bodies(db_path, user_id(db_path, "musap"),
                           assistant_id(db_path))
    assert "ibuprofen" not in bodies[1].lower()
    assert "paracetamol" not in bodies[1].lower()


def test_fees_question_gets_honest_reply(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path, "What is the fee for a check-up?")
    assert b"do not have information about fees" in resp.data
    assert b"clinic team" in resp.data


def test_gibberish_gets_fallback_with_help_list(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path, "xyzzy plugh frobnicate")
    assert b"may not have understood" in resp.data
    assert b"I can help you with" in resp.data


def test_booking_help_gives_steps(env):
    client, db_path = env
    register(client)
    resp = ask(client, db_path, "How do I book an appointment?")
    assert b"To book an appointment" in resp.data
    assert b"Doctors page" in resp.data


# --- Staff threads stay human -------------------------------------------------

def test_no_auto_reply_in_staff_threads(env):
    client, db_path = env
    register(client)
    me = user_id(db_path, "musap")
    khan = user_id(db_path, "khan")
    # Patient messaging a doctor: no assistant message appears.
    client.post(f"/chat/{khan}", data={"body": "Hello Dr Khan"},
                follow_redirects=True)
    assert len(thread_bodies(db_path, me, khan)) == 1
    # Doctor replying to the patient: still no assistant message.
    client.get("/logout")
    login(client, "khan", "khan123")
    client.post(f"/chat/{me}", data={"body": "Hello Musa, how can I help?"},
                follow_redirects=True)
    bodies = thread_bodies(db_path, me, khan)
    assert len(bodies) == 2
    auto = query(db_path, "SELECT * FROM messages WHERE sender_id = ?",
                 (assistant_id(db_path),))
    assert len(auto) == 0
