"""Built-in automated assistant for the patient chat.

The assistant answers patient messages instantly from the platform's own
database: the doctors directory, booked times, and the patient's own
appointments. It never invents information, never gives medical advice,
and never creates bookings — it points patients to the booking page,
where they confirm the appointment themselves.
"""
from __future__ import annotations

import re
from datetime import datetime

ASSISTANT_USERNAME = "assistant"
ASSISTANT_DISPLAY_NAME = "MedNexus Assistant"

HELP_LINES = (
    "I can help you with:\n"
    "- The list of our doctors and their specialisations\n"
    "- A doctor's availability and booked times — ask about a doctor by name\n"
    "- Checking a specific time — name the doctor and give the date and"
    " time, for example 2027-03-10 09:30\n"
    "- How to book an appointment\n"
    "- Your upcoming appointments\n"
    "For anything else, message the clinic team in Chat and they will help"
    " you."
)

_MEDICAL_WORDS = (
    "pain", "fever", "sick", "ill", "symptom", "diagnos", "medicine",
    "medication", "treatment", "prescri", "disease", "infection",
    "bleeding", "vomit", "dizz", "report", "result", "test result",
    "scan result", "not feeling", "health problem", "emergency",
)
_FEE_WORDS = ("fee", "fees", "price", "cost", "charge", "charges")
_FEE_PHRASES = (
    "timing", "timings", "opening hours", "clinic hours", "when do you open",
    "when do you close", "what time do you open", "what time do you close",
)
_BOOKING_WORDS = ("book", "booking", "appointment", "appointments", "how to")
_DOCTOR_WORDS = ("doctor", "doctors", "specialist", "specialists", "list")
_AVAILABILITY_WORDS = ("available", "availability", "free", "slot", "slots")
_GREETING_WORDS = {"hi", "hello", "hey", "salam", "aoa"}
_GREETING_PHRASES = {
    "assalamualaikum", "assalamu alaikum", "good morning", "good afternoon",
    "good evening", "aoa", "salam",
}

_WHEN_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})")


def _has_word(text: str, word: str) -> bool:
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def _has_any(text: str, words) -> bool:
    return any(_has_word(text, word) for word in words)


def _parse_time(value):
    """Parse 'YYYY-MM-DD HH:MM' or 'YYYY-MM-DDTHH:MM' (seconds optional)."""
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value.strip(), fmt)
        except (ValueError, AttributeError):
            continue
    return None


def _format_time(when: datetime) -> str:
    return when.strftime("%Y-%m-%d at %H:%M")


def _doctors(conn):
    return conn.execute("SELECT * FROM doctors ORDER BY name").fetchall()


def _find_doctor(doctors, text: str):
    """Match a doctor named in the message, by full name or by any name
    token (so 'Dr Khan' and 'Khan' both match the doctor named Khan)."""
    for doctor in doctors:
        name = doctor["name"].lower()
        if name and name in text:
            return doctor
        for token in name.split():
            if token in ("dr", "dr.") or len(token) < 3:
                continue
            if _has_word(text, token):
                return doctor
    return None


def _upcoming_bookings(conn, doctor_id: int, now: datetime):
    """Future, non-cancelled appointment times for a doctor, ascending."""
    rows = conn.execute(
        "SELECT scheduled_at FROM appointments WHERE doctor_id = ?"
        " AND LOWER(status) != 'cancelled'", (doctor_id,)).fetchall()
    times = []
    for row in rows:
        when = _parse_time(row["scheduled_at"])
        if when is not None and when >= now:
            times.append(when)
    return sorted(times)


def _doctor_label(doctor) -> str:
    name = doctor["name"]
    return name if name.lower().startswith("dr") else f"Dr {name}"


def _doctors_reply(doctors) -> str:
    lines = ["Our doctors are:"]
    for doctor in doctors:
        lines.append(f"- {_doctor_label(doctor)} — {doctor['specialisation']}")
    lines.append(
        "Ask me about any doctor by name to see their availability, or open"
        " the Doctors page to book an appointment.")
    return "\n".join(lines)


def _availability_reply(conn, doctor, now) -> str:
    label = _doctor_label(doctor)
    booked = _upcoming_bookings(conn, doctor["id"], now)
    if not booked:
        return (f"{label} has no upcoming appointments booked, so all times"
                f" are currently open.\nTo book, open the Doctors page and"
                f" choose Book appointment next to {label}.")
    lines = [f"{label} already has appointments booked at:"]
    for when in booked[:8]:
        lines.append(f"- {_format_time(when)}")
    if len(booked) > 8:
        lines.append(f"- and {len(booked) - 8} more")
    lines.append(
        "Other times are open. To book, open the Doctors page and choose"
        f" Book appointment next to {label}.")
    return "\n".join(lines)


def _summary_reply(conn, doctors, now) -> str:
    lines = ["Here is the next booked time for each doctor:"]
    for doctor in doctors:
        booked = _upcoming_bookings(conn, doctor["id"], now)
        if booked:
            lines.append(
                f"- {_doctor_label(doctor)} — next booked:"
                f" {_format_time(booked[0])}")
        else:
            lines.append(
                f"- {_doctor_label(doctor)} — no upcoming bookings")
    lines.append("Ask me about a doctor by name to see all of their booked"
                 " times.")
    return "\n".join(lines)


def _time_check_reply(conn, doctor, when, now) -> str:
    label = _doctor_label(doctor)
    if when <= now:
        return (f"{_format_time(when)} has already passed — please choose a"
                " future date and time, and I can check it for you.")
    booked = _upcoming_bookings(conn, doctor["id"], now)
    if when in booked:
        lines = [
            f"{label} is not available on {_format_time(when)} — that time"
            " is already booked.",
            f"{label}'s upcoming booked times are:",
        ]
        for other in booked[:8]:
            lines.append(f"- {_format_time(other)}")
        lines.append(
            "Other times are open. To book, open the Doctors page and"
            f" choose Book appointment next to {label}.")
        return "\n".join(lines)
    return (f"{label} is free on {_format_time(when)} — that time is open."
            " To confirm it, open the Doctors page, choose Book appointment"
            f" next to {label}, and select that date and time.")


def _my_appointments_reply(conn, patient_user_row, now) -> str:
    record = conn.execute(
        "SELECT * FROM patients WHERE user_id = ?",
        (patient_user_row["id"],)).fetchone()
    rows = []
    if record is not None:
        rows = conn.execute(
            "SELECT a.*, d.name AS doctor_name FROM appointments a"
            " JOIN doctors d ON d.id = a.doctor_id"
            " WHERE a.patient_id = ? AND LOWER(a.status) != 'cancelled'"
            " ORDER BY a.scheduled_at", (record["id"],)).fetchall()
    upcoming = []
    for row in rows:
        when = _parse_time(row["scheduled_at"])
        if when is not None and when >= now:
            upcoming.append((when, row))
    if not upcoming:
        return ("You have no upcoming appointments.\nTo book one, open the"
                " Doctors page and choose Book appointment next to a"
                " doctor.")
    lines = ["Your upcoming appointments:"]
    for when, row in upcoming:
        lines.append(
            f"- Dr {row['doctor_name']} — {_format_time(when)}"
            f" ({row['status'].capitalize()})")
    lines.append("You can view or cancel them under My Appointments.")
    return "\n".join(lines)


def _is_greeting(text: str) -> bool:
    cleaned = re.sub(r"[^a-z ]", " ", text.lower()).split()
    if not cleaned:
        return False
    phrase = " ".join(cleaned)
    if phrase in _GREETING_PHRASES:
        return True
    return cleaned[0] in _GREETING_WORDS and len(cleaned) <= 3


def generate_reply(conn, patient_user_row, message_text: str) -> str:
    """Answer a patient's chat message from live database data only."""
    text = (message_text or "").lower()
    now = datetime.now()
    doctors = _doctors(conn)
    doctor = _find_doctor(doctors, text)

    # A specific time check needs both a named doctor and a date-time.
    match = _WHEN_RE.search(message_text or "")
    if doctor is not None and match:
        when = _parse_time(match.group(0))
        if when is not None:
            return _time_check_reply(conn, doctor, when, now)

    # The assistant never gives medical advice or interprets results.
    if _has_any(text, _MEDICAL_WORDS):
        return (
            "I am an automated assistant, and I cannot give medical advice,"
            " diagnose symptoms, or explain test or scan results.\n"
            "If you have urgent symptoms — for example severe pain, heavy"
            " bleeding, or difficulty breathing — please seek immediate"
            " medical care.\n"
            "For medical questions, please book an appointment with a"
            " doctor, or message the clinic team in Chat and they will help"
            " you.")

    if ("my appointment" in text or "my booking" in text):
        return _my_appointments_reply(conn, patient_user_row, now)

    if doctor is not None:
        return _availability_reply(conn, doctor, now)

    if _has_any(text, _AVAILABILITY_WORDS):
        return _summary_reply(conn, doctors, now)

    if _has_any(text, _FEE_WORDS) or any(p in text for p in _FEE_PHRASES):
        return (
            "I do not have information about fees or clinic hours — I can"
            " only help with doctors, availability, booking, and your"
            " appointments.\n"
            "Please message the clinic team in Chat and they can confirm"
            " fees and timings for you.")

    if _has_any(text, _BOOKING_WORDS):
        return (
            "To book an appointment:\n"
            "1. Open the Doctors page\n"
            "2. Choose Book appointment next to your doctor — you can see"
            " their booked times on the booking page\n"
            "3. Pick a date and time that is free and add a reason\n"
            "4. Confirm — your booking then appears under My Appointments,"
            " where you can also cancel it.\n"
            "You can also ask me whether a doctor is free at a specific"
            " time before you book.")

    if _has_any(text, _DOCTOR_WORDS):
        return _doctors_reply(doctors)

    if _is_greeting(text):
        first = (patient_user_row["display_name"] or "").split(" ")[0]
        hello = f"Hello {first}, welcome to MedNexus." if first else \
            "Hello, welcome to MedNexus."
        return hello + "\n" + HELP_LINES

    return ("I may not have understood that.\n" + HELP_LINES)
