"""HTTP routes for the MedNexus web platform."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime

from flask import (current_app, flash, redirect, render_template, request,
                   send_from_directory, session, url_for)
from werkzeug.security import generate_password_hash

from . import inference
from .assistant import generate_reply
from .auth import authenticate, current_user, login_required, role_required
from .db import connect

STAFF_ROLES = ("admin", "doctor", "reception")


def parse_appointment_time(value):
    """Parse an appointment timestamp stored as text, accepting both the
    staff form format ('2026-01-15 09:00') and the browser datetime-local
    format ('2026-01-15T09:00'). Returns None when unparseable."""
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value.strip(), fmt)
        except (ValueError, AttributeError):
            continue
    return None

IMAGING_TASKS = {
    "xray": "Chest X-ray",
    "ct": "Abdominal CT",
    "mri": "Brain MRI",
    "mra": "Brain MRA volume",
}

# Tasks that accept a single uploaded image. The MRA model consumes a
# three-dimensional volume, so it is not part of the upload flow.
UPLOAD_TASKS = {key: IMAGING_TASKS[key] for key in ("xray", "ct", "mri")}

MODALITY_LABELS = {"ecg": "ECG", **IMAGING_TASKS}


def register_routes(app) -> None:
    db_path = app.config["DB_PATH"]

    def patient_record(user_id: int):
        """The patients-table record linked to a user account, if any."""
        conn = connect(db_path)
        try:
            return conn.execute(
                "SELECT * FROM patients WHERE user_id = ?",
                (user_id,)).fetchone()
        finally:
            conn.close()

    def unread_message_count(user_id: int) -> int:
        conn = connect(db_path)
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM messages"
                " WHERE recipient_id = ? AND read_at IS NULL",
                (user_id,)).fetchone()[0]
        finally:
            conn.close()

    def save_form_context():
        """Patients and appointments offered by the save-to-record form."""
        conn = connect(db_path)
        try:
            patient_rows = conn.execute(
                "SELECT * FROM patients ORDER BY name").fetchall()
            appointment_rows = conn.execute(
                "SELECT a.id, a.patient_id, a.scheduled_at,"
                " p.name AS patient_name, d.name AS doctor_name"
                " FROM appointments a"
                " JOIN patients p ON p.id = a.patient_id"
                " JOIN doctors d ON d.id = a.doctor_id"
                " ORDER BY a.scheduled_at").fetchall()
        finally:
            conn.close()
        return {"patients": patient_rows, "appointments": appointment_rows}

    def stash_analysis(modality, source, result, figure=None,
                       input_figure=None, detail=None):
        """Remember exactly what an analysis page computed, so the
        save-to-record action stores the shown result rather than a
        recomputation. Example results and upload results are stashed
        under separate keys, because the imaging page can show both at
        once. Figure references point at the rendered files:
        {"kind": "static", "path": ...} for generated platform figures,
        {"kind": "instance", "path": ...} for uploaded-image figures."""
        key = "pending_upload" if source == "upload" else "pending_example"
        session[key] = {
            "modality": modality,
            "source": source,
            "model_label": result.get(
                "model_label", inference.model_label(modality)),
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "uncertainty": result.get("uncertainty_entropy"),
            "probabilities": result["probabilities"],
            "figure": figure,
            "input": input_figure,
            "detail": detail,
        }

    def copy_stashed_figure(ref):
        """Copy a stashed figure into the instance folder under a unique
        name, so a saved analysis keeps its own figure even after the
        analysis pages render newer examples. Returns the stored file
        name, or None when the source file is unavailable."""
        if not ref:
            return None
        if ref["kind"] == "static":
            src = os.path.join(current_app.static_folder, ref["path"])
        else:
            src = os.path.join(current_app.instance_path, "generated",
                               ref["path"])
        if not os.path.exists(src):
            return None
        dest_dir = os.path.join(current_app.instance_path, "generated")
        os.makedirs(dest_dir, exist_ok=True)
        name = (f"analysis_{uuid.uuid4().hex[:12]}_"
                f"{os.path.basename(ref['path'])}")
        shutil.copyfile(src, os.path.join(dest_dir, name))
        return name

    @app.context_processor
    def inject_user():
        user = current_user()
        unread = unread_message_count(user["id"]) if user else 0
        assistant_id = None
        if user and user["role"] == "patient":
            conn = connect(db_path)
            try:
                row = conn.execute(
                    "SELECT id FROM users WHERE role = 'assistant'"
                ).fetchone()
                assistant_id = row["id"] if row else None
            finally:
                conn.close()
        return {"user": user, "unread_messages": unread,
                "assistant_id": assistant_id}

    @app.route("/")
    def index():
        if current_user() is None:
            return redirect(url_for("login"))
        return redirect(url_for("dashboard"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            row = authenticate(db_path, request.form.get("username", ""),
                               request.form.get("password", ""))
            if row is None:
                flash("Invalid username or password.", "danger")
            else:
                session.clear()
                session["user_id"] = row["id"]
                session["username"] = row["username"]
                session["role"] = row["role"]
                session["display_name"] = row["display_name"]
                return redirect(url_for("dashboard"))
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user() is not None:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            # Usernames are case-insensitive, matching the sign-in rules.
            username = request.form.get("username", "").strip().lower()
            password = request.form.get("password", "")
            contact = request.form.get("contact", "").strip()
            sex = request.form.get("sex", "M")
            if sex not in ("M", "F"):
                sex = "M"
            try:
                age = int(request.form.get("age", ""))
            except (TypeError, ValueError):
                age = None
            if (not name or not username or not password
                    or age is None or not 0 <= age <= 120):
                flash("Please complete all required fields.", "danger")
                return render_template("register.html")
            conn = connect(db_path)
            try:
                taken = conn.execute(
                    "SELECT id FROM users WHERE username = ? COLLATE NOCASE",
                    (username,)).fetchone()
                if taken is not None:
                    flash("That username is already taken — please choose"
                          " another.", "danger")
                    return render_template("register.html")
                cursor = conn.execute(
                    "INSERT INTO users (username, password_hash, role,"
                    " display_name) VALUES (?, ?, 'patient', ?)",
                    (username, generate_password_hash(password), name))
                user_id = cursor.lastrowid
                conn.execute(
                    "INSERT INTO patients (name, age, sex, contact, note,"
                    " user_id) VALUES (?, ?, ?, ?, '', ?)",
                    (name, age, sex, contact, user_id))
                conn.commit()
                row = conn.execute("SELECT * FROM users WHERE id = ?",
                                   (user_id,)).fetchone()
            finally:
                conn.close()
            session.clear()
            session["user_id"] = row["id"]
            session["username"] = row["username"]
            session["role"] = row["role"]
            session["display_name"] = row["display_name"]
            flash("Welcome to MedNexus — your account is ready.", "success")
            return redirect(url_for("dashboard"))
        return render_template("register.html")

    @app.route("/dashboard")
    @login_required
    def dashboard():
        user = current_user()
        if user["role"] == "patient":
            record = patient_record(user["id"])
            upcoming = []
            if record is not None:
                conn = connect(db_path)
                try:
                    upcoming = conn.execute(
                        "SELECT a.*, d.name AS doctor_name"
                        " FROM appointments a"
                        " JOIN doctors d ON d.id = a.doctor_id"
                        " WHERE a.patient_id = ?"
                        " AND LOWER(a.status) = 'scheduled'"
                        " ORDER BY a.scheduled_at LIMIT 5",
                        (record["id"],)).fetchall()
                finally:
                    conn.close()
            return render_template("patient_dashboard.html", upcoming=upcoming)
        conn = connect(db_path)
        try:
            counts = {
                "patients": conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0],
                "doctors": conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0],
                "appointments": conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0],
                "scheduled": conn.execute(
                    "SELECT COUNT(*) FROM appointments"
                    " WHERE LOWER(status) = 'scheduled'"
                ).fetchone()[0],
            }
            upcoming = conn.execute(
                "SELECT a.*, p.name AS patient_name, d.name AS doctor_name"
                " FROM appointments a"
                " JOIN patients p ON p.id = a.patient_id"
                " JOIN doctors d ON d.id = a.doctor_id"
                " ORDER BY a.scheduled_at LIMIT 5"
            ).fetchall()
        finally:
            conn.close()
        return render_template("dashboard.html", counts=counts, upcoming=upcoming)

    @app.route("/patients")
    @role_required(*STAFF_ROLES)
    def patients():
        conn = connect(db_path)
        try:
            rows = conn.execute("SELECT * FROM patients ORDER BY id").fetchall()
        finally:
            conn.close()
        return render_template("patients.html", patients=rows)

    @app.route("/patients/add", methods=["POST"])
    @role_required("admin", "reception")
    def add_patient():
        conn = connect(db_path)
        try:
            conn.execute(
                "INSERT INTO patients (name, age, sex, contact, note) VALUES (?, ?, ?, ?, ?)",
                (request.form["name"], int(request.form["age"]), request.form["sex"],
                 request.form.get("contact", ""), request.form.get("note", "")),
            )
            conn.commit()
        finally:
            conn.close()
        flash("Patient record added.", "success")
        return redirect(url_for("patients"))

    @app.route("/patients/<int:patient_id>/edit", methods=["GET", "POST"])
    @role_required("admin")
    def edit_patient(patient_id):
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT * FROM patients WHERE id = ?",
                               (patient_id,)).fetchone()
            if row is None:
                flash("That patient record was not found.", "warning")
                return redirect(url_for("patients"))
            if request.method == "POST":
                conn.execute(
                    "UPDATE patients SET name = ?, age = ?, sex = ?,"
                    " contact = ?, note = ? WHERE id = ?",
                    (request.form["name"], int(request.form["age"]),
                     request.form["sex"], request.form.get("contact", ""),
                     request.form.get("note", ""), patient_id))
                conn.commit()
                flash("Patient record updated.", "success")
                return redirect(url_for("patients"))
        finally:
            conn.close()
        return render_template("edit_patient.html", patient=row)

    @app.route("/patients/<int:patient_id>/delete", methods=["POST"])
    @role_required("admin")
    def delete_patient(patient_id):
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT * FROM patients WHERE id = ?",
                               (patient_id,)).fetchone()
            if row is None:
                flash("That patient record was not found.", "warning")
                return redirect(url_for("patients"))
            # Saved analyses stay on record; they lose the patient link
            # (and the link to the patient's appointments) and are shown
            # without a name. The appointments themselves cannot outlive
            # the patient record, so they are removed with it.
            conn.execute(
                "UPDATE analyses SET appointment_id = NULL"
                " WHERE appointment_id IN"
                " (SELECT id FROM appointments WHERE patient_id = ?)",
                (patient_id,))
            conn.execute("UPDATE analyses SET patient_id = NULL"
                         " WHERE patient_id = ?", (patient_id,))
            conn.execute("DELETE FROM appointments WHERE patient_id = ?",
                         (patient_id,))
            conn.execute("DELETE FROM patients WHERE id = ?",
                         (patient_id,))
            conn.commit()
        finally:
            conn.close()
        flash("Patient record deleted.", "success")
        return redirect(url_for("patients"))

    @app.route("/doctors")
    @login_required
    def doctors():
        conn = connect(db_path)
        try:
            rows = conn.execute("SELECT * FROM doctors ORDER BY id").fetchall()
        finally:
            conn.close()
        return render_template("doctors.html", doctors=rows)

    @app.route("/doctors/add", methods=["POST"])
    @role_required("admin")
    def add_doctor():
        conn = connect(db_path)
        try:
            conn.execute(
                "INSERT INTO doctors (name, specialisation, contact) VALUES (?, ?, ?)",
                (request.form["name"], request.form["specialisation"],
                 request.form.get("contact", "")),
            )
            conn.commit()
        finally:
            conn.close()
        flash("Doctor record added.", "success")
        return redirect(url_for("doctors"))

    @app.route("/doctors/<int:doctor_id>/edit", methods=["GET", "POST"])
    @role_required("admin")
    def edit_doctor(doctor_id):
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT * FROM doctors WHERE id = ?",
                               (doctor_id,)).fetchone()
            if row is None:
                flash("That doctor record was not found.", "warning")
                return redirect(url_for("doctors"))
            if request.method == "POST":
                conn.execute(
                    "UPDATE doctors SET name = ?, specialisation = ?,"
                    " contact = ? WHERE id = ?",
                    (request.form["name"], request.form["specialisation"],
                     request.form.get("contact", ""), doctor_id))
                conn.commit()
                flash("Doctor record updated.", "success")
                return redirect(url_for("doctors"))
        finally:
            conn.close()
        return render_template("edit_doctor.html", doctor=row)

    @app.route("/doctors/<int:doctor_id>/delete", methods=["POST"])
    @role_required("admin")
    def delete_doctor(doctor_id):
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT * FROM doctors WHERE id = ?",
                               (doctor_id,)).fetchone()
            if row is None:
                flash("That doctor record was not found.", "warning")
                return redirect(url_for("doctors"))
            booked = conn.execute(
                "SELECT COUNT(*) AS n FROM appointments"
                " WHERE doctor_id = ?", (doctor_id,)).fetchone()["n"]
            if booked:
                flash("This doctor has appointments on record and cannot"
                      " be deleted. Remove those appointments first.",
                      "danger")
                return redirect(url_for("doctors"))
            conn.execute("DELETE FROM doctors WHERE id = ?", (doctor_id,))
            conn.commit()
        finally:
            conn.close()
        flash("Doctor record deleted.", "success")
        return redirect(url_for("doctors"))

    @app.route("/appointments")
    @role_required(*STAFF_ROLES)
    def appointments():
        conn = connect(db_path)
        try:
            rows = conn.execute(
                "SELECT a.*, p.name AS patient_name, d.name AS doctor_name"
                " FROM appointments a"
                " JOIN patients p ON p.id = a.patient_id"
                " JOIN doctors d ON d.id = a.doctor_id"
                " ORDER BY a.scheduled_at"
            ).fetchall()
            patient_rows = conn.execute("SELECT * FROM patients ORDER BY name").fetchall()
            doctor_rows = conn.execute("SELECT * FROM doctors ORDER BY name").fetchall()
        finally:
            conn.close()
        return render_template("appointments.html", appointments=rows,
                               patients=patient_rows, doctors=doctor_rows)

    @app.route("/appointments/add", methods=["POST"])
    @role_required("admin", "reception")
    def add_appointment():
        conn = connect(db_path)
        try:
            conn.execute(
                "INSERT INTO appointments (patient_id, doctor_id, scheduled_at, status, reason)"
                " VALUES (?, ?, ?, 'scheduled', ?)",
                (int(request.form["patient_id"]), int(request.form["doctor_id"]),
                 request.form["scheduled_at"], request.form.get("reason", "")),
            )
            conn.commit()
        finally:
            conn.close()
        flash("Appointment scheduled.", "success")
        return redirect(url_for("appointments"))

    @app.route("/appointments/<int:appointment_id>/edit",
               methods=["GET", "POST"])
    @role_required("admin")
    def edit_appointment(appointment_id):
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT * FROM appointments WHERE id = ?",
                               (appointment_id,)).fetchone()
            if row is None:
                flash("That appointment was not found.", "warning")
                return redirect(url_for("appointments"))
            if request.method == "POST":
                conn.execute(
                    "UPDATE appointments SET patient_id = ?,"
                    " doctor_id = ?, scheduled_at = ?, status = ?,"
                    " reason = ? WHERE id = ?",
                    (int(request.form["patient_id"]),
                     int(request.form["doctor_id"]),
                     request.form["scheduled_at"], request.form["status"],
                     request.form.get("reason", ""), appointment_id))
                conn.commit()
                flash("Appointment updated.", "success")
                return redirect(url_for("appointments"))
            patient_rows = conn.execute(
                "SELECT * FROM patients ORDER BY name").fetchall()
            doctor_rows = conn.execute(
                "SELECT * FROM doctors ORDER BY name").fetchall()
        finally:
            conn.close()
        return render_template("edit_appointment.html", appointment=row,
                               patients=patient_rows, doctors=doctor_rows)

    @app.route("/appointments/<int:appointment_id>/delete",
               methods=["POST"])
    @role_required("admin")
    def delete_appointment(appointment_id):
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT * FROM appointments WHERE id = ?",
                               (appointment_id,)).fetchone()
            if row is None:
                flash("That appointment was not found.", "warning")
                return redirect(url_for("appointments"))
            conn.execute("UPDATE analyses SET appointment_id = NULL"
                         " WHERE appointment_id = ?", (appointment_id,))
            conn.execute("DELETE FROM appointments WHERE id = ?",
                         (appointment_id,))
            conn.commit()
        finally:
            conn.close()
        flash("Appointment deleted.", "success")
        return redirect(url_for("appointments"))

    @app.route("/search")
    @role_required(*STAFF_ROLES)
    def search():
        q = request.args.get("q", "").strip()
        patient_rows = []
        doctor_rows = []
        appointment_rows = []
        if q:
            like = f"%{q}%"
            conn = connect(db_path)
            try:
                patient_rows = conn.execute(
                    "SELECT * FROM patients WHERE name LIKE ?"
                    " OR contact LIKE ? OR note LIKE ? ORDER BY name",
                    (like, like, like)).fetchall()
                doctor_rows = conn.execute(
                    "SELECT * FROM doctors WHERE name LIKE ?"
                    " OR specialisation LIKE ? ORDER BY name",
                    (like, like)).fetchall()
                appointment_rows = conn.execute(
                    "SELECT a.*, p.name AS patient_name,"
                    " d.name AS doctor_name FROM appointments a"
                    " JOIN patients p ON p.id = a.patient_id"
                    " JOIN doctors d ON d.id = a.doctor_id"
                    " WHERE p.name LIKE ? OR d.name LIKE ?"
                    " OR a.reason LIKE ? ORDER BY a.scheduled_at",
                    (like, like, like)).fetchall()
            finally:
                conn.close()
        return render_template("search.html", q=q, patients=patient_rows,
                               doctors=doctor_rows,
                               appointments=appointment_rows)

    @app.route("/book", methods=["GET", "POST"])
    @role_required("patient")
    def book():
        record = patient_record(current_user()["id"])
        if record is None:
            flash("Your patient record could not be found. Please contact"
                  " the clinic.", "danger")
            return redirect(url_for("dashboard"))
        conn = connect(db_path)
        try:
            doctor_rows = conn.execute(
                "SELECT * FROM doctors ORDER BY name").fetchall()
            if request.method == "POST":
                doctor_id = request.form.get("doctor_id", type=int)
                doctor = None
                if doctor_id is not None:
                    doctor = conn.execute(
                        "SELECT * FROM doctors WHERE id = ?",
                        (doctor_id,)).fetchone()
                if doctor is None:
                    flash("Please choose a doctor.", "danger")
                    return redirect(url_for("book"))
                when = parse_appointment_time(
                    request.form.get("scheduled_at", ""))
                if when is None:
                    flash("Please choose a valid date and time.", "danger")
                    return redirect(url_for("book", doctor_id=doctor_id))
                if when <= datetime.now():
                    flash("Please choose a time in the future.", "danger")
                    return redirect(url_for("book", doctor_id=doctor_id))
                taken = conn.execute(
                    "SELECT scheduled_at FROM appointments"
                    " WHERE doctor_id = ? AND LOWER(status) != 'cancelled'",
                    (doctor_id,)).fetchall()
                if any(parse_appointment_time(row["scheduled_at"]) == when
                       for row in taken):
                    flash(f"Dr {doctor['name']} is not available at that"
                          " time — please choose another time.", "danger")
                    return redirect(url_for("book", doctor_id=doctor_id))
                conn.execute(
                    "INSERT INTO appointments (patient_id, doctor_id,"
                    " scheduled_at, status, reason)"
                    " VALUES (?, ?, ?, 'Scheduled', ?)",
                    (record["id"], doctor_id,
                     when.strftime("%Y-%m-%d %H:%M"),
                     request.form.get("reason", "").strip()))
                conn.commit()
                flash("Appointment booked.", "success")
                return redirect(url_for("my_appointments"))
            selected_id = request.args.get("doctor_id", default=None,
                                           type=int)
            booked = []
            if selected_id is not None:
                booked = conn.execute(
                    "SELECT scheduled_at, status FROM appointments"
                    " WHERE doctor_id = ? AND LOWER(status) != 'cancelled'"
                    " ORDER BY scheduled_at",
                    (selected_id,)).fetchall()
        finally:
            conn.close()
        return render_template("book.html", doctors=doctor_rows,
                               selected_id=selected_id, booked=booked)

    @app.route("/my/appointments")
    @role_required("patient")
    def my_appointments():
        record = patient_record(current_user()["id"])
        rows = []
        if record is not None:
            conn = connect(db_path)
            try:
                found = conn.execute(
                    "SELECT a.*, d.name AS doctor_name,"
                    " d.specialisation AS doctor_specialisation"
                    " FROM appointments a"
                    " JOIN doctors d ON d.id = a.doctor_id"
                    " WHERE a.patient_id = ? ORDER BY a.scheduled_at",
                    (record["id"],)).fetchall()
            finally:
                conn.close()
            rows = [dict(row, cancellable=row["status"].lower() == "scheduled")
                    for row in found]
        return render_template("my_appointments.html", appointments=rows)

    @app.route("/my/appointments/<int:appointment_id>/cancel",
               methods=["POST"])
    @role_required("patient")
    def cancel_appointment(appointment_id):
        record = patient_record(current_user()["id"])
        conn = connect(db_path)
        try:
            appt = conn.execute(
                "SELECT * FROM appointments WHERE id = ?",
                (appointment_id,)).fetchone()
            if (record is None or appt is None
                    or appt["patient_id"] != record["id"]):
                flash("That appointment is not available.", "warning")
                return redirect(url_for("my_appointments"))
            if appt["status"].lower() != "scheduled":
                flash("That appointment can no longer be cancelled.",
                      "warning")
                return redirect(url_for("my_appointments"))
            conn.execute(
                "UPDATE appointments SET status = 'Cancelled' WHERE id = ?",
                (appointment_id,))
            conn.commit()
        finally:
            conn.close()
        flash("Appointment cancelled.", "success")
        return redirect(url_for("my_appointments"))

    @app.route("/analysis/ecg")
    @role_required("admin", "doctor")
    def ecg_analysis():
        result = inference.ecg_analysis()
        if result is not None:
            stash_analysis(
                "ecg", "example", result,
                figure={"kind": "static", "path": result["trace_image"]},
                detail=f"Record {result['record_id']} · Recorded category:"
                       f" {result['true_class']}")
        return render_template("ecg_analysis.html", result=result,
                               **save_form_context())

    @app.route("/analysis/imaging")
    @role_required("admin", "doctor")
    def imaging_analysis():
        task = request.args.get("task", "xray")
        if task not in IMAGING_TASKS:
            task = "xray"
        index = request.args.get("index", default=0, type=int)
        result = inference.imaging_analysis(task, index)
        if result is not None:
            stash_analysis(
                task, "example", result,
                figure={"kind": "static", "path": result["overlay_image"]},
                input_figure={"kind": "static",
                              "path": result["input_image"]},
                detail=f"Held-out example {result['index'] + 1} of "
                       f"{result['n_test']} · Recorded category: "
                       f"{result['true_class']}")
        return render_template("imaging.html", result=result, task=task,
                               task_label=IMAGING_TASKS[task], tasks=IMAGING_TASKS,
                               upload_tasks=UPLOAD_TASKS,
                               **save_form_context())

    @app.route("/analysis/imaging/upload", methods=["POST"])
    @role_required("admin", "doctor")
    def imaging_upload():
        task = request.form.get("task", "xray")
        if task not in UPLOAD_TASKS:
            task = "xray"
        upload = request.files.get("image")
        if upload is None or upload.filename == "":
            flash("Please choose an image file to upload.", "warning")
            return redirect(url_for("imaging_analysis", task=task))
        out_dir = os.path.join(current_app.instance_path, "generated")
        try:
            result = inference.imaging_upload_analysis(task, upload.read(), out_dir)
        except ValueError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("imaging_analysis", task=task))
        if result is None:
            flash("The trained imaging model for this task is not available yet.",
                  "warning")
            return redirect(url_for("imaging_analysis", task=task))
        input_file = result.pop("input_file")
        overlay_file = result.pop("overlay_file")
        result["input_image"] = url_for("imaging_upload_figure",
                                        name=input_file)
        result["overlay_image"] = url_for("imaging_upload_figure",
                                          name=overlay_file)
        # Persist the outcome so a formatted report can be generated for it.
        session["last_upload_result"] = {
            "task": task,
            "task_label": IMAGING_TASKS[task],
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "uncertainty_entropy": result["uncertainty_entropy"],
            "probabilities": result["probabilities"],
            "model_label": result.get("model_label"),
            "input_image": result["input_image"],
            "overlay_image": result["overlay_image"],
        }
        # The same outcome can also be saved to a patient record.
        stash_analysis(
            task, "upload", result,
            figure={"kind": "instance", "path": overlay_file},
            input_figure={"kind": "instance", "path": input_file},
            detail="Uploaded image")
        builtin = inference.imaging_analysis(task, 0)
        if builtin is not None:
            stash_analysis(
                task, "example", builtin,
                figure={"kind": "static", "path": builtin["overlay_image"]},
                input_figure={"kind": "static",
                              "path": builtin["input_image"]},
                detail=f"Held-out example {builtin['index'] + 1} of "
                       f"{builtin['n_test']} · Recorded category: "
                       f"{builtin['true_class']}")
        return render_template("imaging.html", result=builtin, task=task,
                               task_label=IMAGING_TASKS[task], tasks=IMAGING_TASKS,
                               upload_tasks=UPLOAD_TASKS, upload_result=result,
                               **save_form_context())

    @app.route("/analysis/imaging/upload/figure/<name>")
    @role_required("admin", "doctor")
    def imaging_upload_figure(name):
        directory = os.path.join(current_app.instance_path, "generated")
        return send_from_directory(directory, name)

    @app.route("/chat")
    @login_required
    def chat():
        me = current_user()
        conn = connect(db_path)
        try:
            if me["role"] == "patient":
                # Patients can reach the automated assistant and the clinic
                # team only, never other patients. Staff see every other
                # account except the assistant, including patients, so
                # they can reply.
                others = conn.execute(
                    "SELECT * FROM users WHERE id != ?"
                    " AND role IN ('assistant', 'admin', 'doctor', 'reception')"
                    " ORDER BY display_name",
                    (me["id"],)).fetchall()
            else:
                others = conn.execute(
                    "SELECT * FROM users WHERE id != ?"
                    " AND role != 'assistant' ORDER BY display_name",
                    (me["id"],)).fetchall()
            conversations = []
            for other in others:
                last = conn.execute(
                    "SELECT * FROM messages"
                    " WHERE (sender_id = ? AND recipient_id = ?)"
                    " OR (sender_id = ? AND recipient_id = ?)"
                    " ORDER BY id DESC LIMIT 1",
                    (me["id"], other["id"], other["id"], me["id"])).fetchone()
                unread = conn.execute(
                    "SELECT COUNT(*) FROM messages"
                    " WHERE sender_id = ? AND recipient_id = ?"
                    " AND read_at IS NULL",
                    (other["id"], me["id"])).fetchone()[0]
                conversations.append(
                    {"user": other, "last": last, "unread": unread})
            if me["role"] == "patient":
                # The assistant always heads the patient's list.
                conversations.sort(
                    key=lambda c: c["user"]["role"] != "assistant")
        finally:
            conn.close()
        return render_template("chat.html", conversations=conversations)

    @app.route("/chat/<int:user_id>", methods=["GET", "POST"])
    @login_required
    def chat_thread(user_id):
        me = current_user()
        conn = connect(db_path)
        try:
            other = conn.execute("SELECT * FROM users WHERE id = ?",
                                 (user_id,)).fetchone()
            if (other is None or other["id"] == me["id"]
                    or (me["role"] == "patient"
                        and other["role"] == "patient")
                    or (other["role"] == "assistant"
                        and me["role"] != "patient")):
                flash("That conversation is not available.", "warning")
                return redirect(url_for("chat"))
            if request.method == "POST":
                body = request.form.get("body", "").strip()
                if not body:
                    flash("Please write a message before sending.", "warning")
                    return redirect(url_for("chat_thread", user_id=user_id))
                conn.execute(
                    "INSERT INTO messages (sender_id, recipient_id, body)"
                    " VALUES (?, ?, ?)",
                    (me["id"], user_id, body))
                if other["role"] == "assistant" and me["role"] == "patient":
                    # The assistant answers instantly, from live data,
                    # inside the same request. Staff threads never get an
                    # automated reply.
                    reply = generate_reply(conn, me, body)
                    conn.execute(
                        "INSERT INTO messages (sender_id, recipient_id,"
                        " body) VALUES (?, ?, ?)",
                        (user_id, me["id"], reply))
                conn.commit()
                return redirect(url_for("chat_thread", user_id=user_id))
            conn.execute(
                "UPDATE messages SET read_at = datetime('now')"
                " WHERE sender_id = ? AND recipient_id = ?"
                " AND read_at IS NULL",
                (user_id, me["id"]))
            conn.commit()
            thread = conn.execute(
                "SELECT m.*, u.display_name AS sender_name FROM messages m"
                " JOIN users u ON u.id = m.sender_id"
                " WHERE (m.sender_id = ? AND m.recipient_id = ?)"
                " OR (m.sender_id = ? AND m.recipient_id = ?)"
                " ORDER BY m.id",
                (me["id"], user_id, user_id, me["id"])).fetchall()
        finally:
            conn.close()
        return render_template("chat_thread.html", other=other,
                               thread=thread, me=me)

    @app.route("/analysis/ecg/report")
    @role_required("admin", "doctor", "reception")
    def ecg_report():
        result = inference.ecg_analysis()
        if result is None:
            flash("The trained ECG model artifacts are not available yet.",
                  "warning")
            return redirect(url_for("ecg_analysis"))
        return render_template(
            "report.html", report_title="ECG analysis report",
            generated_at=datetime.now().strftime("%d %B %Y, %H:%M"),
            modality="ECG", result=result,
            figure=url_for("static", filename=result["trace_image"]),
            figure_label="12-lead ECG trace",
            detail=f"Record {result['record_id']} · Recorded category: "
                   f"{result['true_class']}")

    @app.route("/analysis/imaging/report")
    @role_required("admin", "doctor", "reception")
    def imaging_report():
        task = request.args.get("task", "xray")
        if task not in IMAGING_TASKS:
            task = "xray"
        index = request.args.get("index", default=0, type=int)
        result = inference.imaging_analysis(task, index)
        if result is None:
            flash("The trained imaging model for this task is not available"
                  " yet.", "warning")
            return redirect(url_for("imaging_analysis", task=task))
        return render_template(
            "report.html",
            report_title=f"Imaging analysis report — {IMAGING_TASKS[task]}",
            generated_at=datetime.now().strftime("%d %B %Y, %H:%M"),
            modality=IMAGING_TASKS[task], result=result,
            figure=url_for("static", filename=result["overlay_image"]),
            figure_label="Grad-CAM++ overlay",
            input_figure=url_for("static", filename=result["input_image"]),
            detail=f"Held-out example {result['index'] + 1} of "
                   f"{result['n_test']} · Recorded category: "
                   f"{result['true_class']}")

    @app.route("/analysis/imaging/report/upload")
    @role_required("admin", "doctor", "reception")
    def imaging_upload_report():
        stored = session.get("last_upload_result")
        if not stored:
            flash("No uploaded image has been analysed in this session yet.",
                  "warning")
            return redirect(url_for("imaging_analysis"))
        return render_template(
            "report.html",
            report_title=f"Imaging analysis report — {stored['task_label']}",
            generated_at=datetime.now().strftime("%d %B %Y, %H:%M"),
            modality=stored["task_label"], result=stored,
            figure=stored["overlay_image"], figure_label="Grad-CAM++ overlay",
            input_figure=stored["input_image"], detail="Uploaded image")

    # ------------------------------------------------------------------
    # Saved analysis records: analyses linked to patients, with a
    # clinician decision recorded against each one.
    # ------------------------------------------------------------------

    def fetch_analysis(analysis_id):
        conn = connect(db_path)
        try:
            return conn.execute(
                "SELECT a.*, p.name AS patient_name,"
                " u.display_name AS creator_name, u.role AS creator_role,"
                " d.display_name AS decider_name"
                " FROM analyses a"
                " LEFT JOIN patients p ON p.id = a.patient_id"
                " JOIN users u ON u.id = a.created_by"
                " LEFT JOIN users d ON d.id = a.decided_by"
                " WHERE a.id = ?",
                (analysis_id,)).fetchone()
        finally:
            conn.close()

    @app.route("/analyses/save", methods=["POST"])
    @role_required("admin", "doctor")
    def save_analysis():
        modality = request.form.get("modality", "")
        source = request.form.get("source", "")
        key = "pending_upload" if source == "upload" else "pending_example"
        stash = session.get(key)
        if (not stash or stash["modality"] != modality
                or stash["source"] != source):
            flash("Please reopen the analysis and try saving again.",
                  "warning")
            return redirect(url_for("dashboard"))
        patient_id = request.form.get("patient_id", type=int)
        appointment_id = request.form.get("appointment_id", type=int)
        conn = connect(db_path)
        try:
            patient = None
            if patient_id is not None:
                patient = conn.execute(
                    "SELECT * FROM patients WHERE id = ?",
                    (patient_id,)).fetchone()
            if patient is None:
                flash("Please choose a patient for this analysis.", "danger")
                return redirect(url_for("dashboard"))
            if appointment_id is not None:
                appt = conn.execute(
                    "SELECT * FROM appointments WHERE id = ?",
                    (appointment_id,)).fetchone()
                if appt is None or appt["patient_id"] != patient_id:
                    flash("That appointment does not belong to the chosen"
                          " patient.", "danger")
                    return redirect(url_for("dashboard"))
            figure_name = copy_stashed_figure(stash.get("figure"))
            input_name = copy_stashed_figure(stash.get("input"))
            cursor = conn.execute(
                "INSERT INTO analyses (patient_id, appointment_id,"
                " modality, source, model_label, predicted_class,"
                " confidence, uncertainty, probabilities, figure_path,"
                " input_path, detail, created_by)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (patient_id, appointment_id, stash["modality"],
                 stash["source"], stash["model_label"],
                 stash["predicted_class"], stash["confidence"],
                 stash["uncertainty"],
                 json.dumps(stash["probabilities"]),
                 figure_name, input_name, stash.get("detail"),
                 current_user()["id"]))
            conn.commit()
            analysis_id = cursor.lastrowid
        finally:
            conn.close()
        flash("Analysis saved to the patient record.", "success")
        return redirect(url_for("analysis_detail", analysis_id=analysis_id))

    @app.route("/analyses")
    @role_required(*STAFF_ROLES)
    def analyses():
        conn = connect(db_path)
        try:
            rows = conn.execute(
                "SELECT a.*, p.name AS patient_name,"
                " u.display_name AS creator_name"
                " FROM analyses a"
                " LEFT JOIN patients p ON p.id = a.patient_id"
                " JOIN users u ON u.id = a.created_by"
                " ORDER BY a.id DESC").fetchall()
            stat_rows = conn.execute(
                "SELECT modality, COUNT(*) AS total,"
                " SUM(clinician_decision IS NOT NULL) AS decided,"
                " SUM(clinician_decision = 'agree') AS agreed"
                " FROM analyses GROUP BY modality").fetchall()
        finally:
            conn.close()
        stats = []
        for row in stat_rows:
            decided = row["decided"] or 0
            agreed = row["agreed"] or 0
            stats.append({
                "modality": row["modality"],
                "label": MODALITY_LABELS.get(row["modality"],
                                             row["modality"]),
                "total": row["total"],
                "decided": decided,
                "agreed": agreed,
                "agreement_pct": (round(100.0 * agreed / decided, 1)
                                  if decided else None),
            })
        return render_template("analyses.html", analyses=rows, stats=stats,
                               modality_labels=MODALITY_LABELS)

    @app.route("/analyses/<int:analysis_id>")
    @role_required(*STAFF_ROLES)
    def analysis_detail(analysis_id):
        row = fetch_analysis(analysis_id)
        if row is None:
            flash("That analysis record was not found.", "warning")
            return redirect(url_for("analyses"))
        appointment = None
        if row["appointment_id"] is not None:
            conn = connect(db_path)
            try:
                appointment = conn.execute(
                    "SELECT a.*, d.name AS doctor_name FROM appointments a"
                    " JOIN doctors d ON d.id = a.doctor_id WHERE a.id = ?",
                    (row["appointment_id"],)).fetchone()
            finally:
                conn.close()
        return render_template(
            "analysis_detail.html", analysis=row,
            probabilities=json.loads(row["probabilities"]),
            appointment=appointment,
            modality_label=MODALITY_LABELS.get(row["modality"],
                                               row["modality"]))

    @app.route("/analyses/<int:analysis_id>/decide", methods=["POST"])
    @role_required("admin", "doctor")
    def analysis_decide(analysis_id):
        decision = request.form.get("decision", "")
        note = request.form.get("note", "").strip()
        if decision not in ("agree", "disagree"):
            flash("Please choose whether you agree with the assessment.",
                  "danger")
            return redirect(url_for("analysis_detail",
                                    analysis_id=analysis_id))
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT * FROM analyses WHERE id = ?",
                               (analysis_id,)).fetchone()
            if row is None:
                flash("That analysis record was not found.", "warning")
                return redirect(url_for("analyses"))
            if row["clinician_decision"] is not None:
                flash("A decision has already been recorded for this"
                      " analysis.", "warning")
                return redirect(url_for("analysis_detail",
                                        analysis_id=analysis_id))
            conn.execute(
                "UPDATE analyses SET clinician_decision = ?,"
                " clinician_note = ?, decided_by = ?,"
                " decided_at = datetime('now') WHERE id = ?",
                (decision, note or None, current_user()["id"], analysis_id))
            conn.commit()
        finally:
            conn.close()
        flash("Decision recorded.", "success")
        return redirect(url_for("analysis_detail",
                                analysis_id=analysis_id))

    @app.route("/analyses/<int:analysis_id>/delete", methods=["POST"])
    @role_required("admin")
    def delete_analysis(analysis_id):
        conn = connect(db_path)
        try:
            row = conn.execute("SELECT id FROM analyses WHERE id = ?",
                               (analysis_id,)).fetchone()
            if row is None:
                flash("That analysis record was not found.", "warning")
                return redirect(url_for("analyses"))
            conn.execute("DELETE FROM analyses WHERE id = ?",
                         (analysis_id,))
            conn.commit()
        finally:
            conn.close()
        flash("Analysis record deleted.", "success")
        return redirect(url_for("analyses"))

    @app.route("/analyses/<int:analysis_id>/figure/<name>")
    @login_required
    def analysis_figure(analysis_id, name):
        row = fetch_analysis(analysis_id)
        if row is None or name not in (row["figure_path"], row["input_path"]):
            flash("That figure is not available.", "warning")
            return redirect(url_for("dashboard"))
        user = current_user()
        if user["role"] == "patient":
            record = patient_record(user["id"])
            if record is None or row["patient_id"] != record["id"]:
                flash("That figure is not available.", "warning")
                return redirect(url_for("dashboard"))
        elif user["role"] not in STAFF_ROLES:
            flash("That figure is not available.", "warning")
            return redirect(url_for("dashboard"))
        directory = os.path.join(current_app.instance_path, "generated")
        return send_from_directory(directory, name)

    # ------------------------------------------------------------------
    # Patient-facing reports: analyses saved against the signed-in
    # patient's own record.
    # ------------------------------------------------------------------

    @app.route("/my/reports")
    @role_required("patient")
    def my_reports():
        record = patient_record(current_user()["id"])
        rows = []
        if record is not None:
            conn = connect(db_path)
            try:
                rows = conn.execute(
                    "SELECT * FROM analyses WHERE patient_id = ?"
                    " ORDER BY id DESC",
                    (record["id"],)).fetchall()
            finally:
                conn.close()
        return render_template("my_reports.html", reports=rows,
                               modality_labels=MODALITY_LABELS)

    @app.route("/my/reports/<int:analysis_id>")
    @role_required("patient")
    def my_report_detail(analysis_id):
        record = patient_record(current_user()["id"])
        row = fetch_analysis(analysis_id)
        if (record is None or row is None
                or row["patient_id"] != record["id"]):
            flash("That report is not available.", "warning")
            return redirect(url_for("my_reports"))
        try:
            created = datetime.strptime(
                row["created_at"], "%Y-%m-%d %H:%M:%S").strftime(
                    "%d %B %Y, %H:%M")
        except (TypeError, ValueError):
            created = row["created_at"]
        result = {
            "predicted_class": row["predicted_class"],
            "confidence": row["confidence"],
            "uncertainty_entropy": row["uncertainty"],
            "probabilities": json.loads(row["probabilities"]),
        }
        figure = None
        input_figure = None
        if row["figure_path"]:
            figure = url_for("analysis_figure", analysis_id=row["id"],
                             name=row["figure_path"])
        if row["input_path"]:
            input_figure = url_for("analysis_figure",
                                   analysis_id=row["id"],
                                   name=row["input_path"])
        label = MODALITY_LABELS.get(row["modality"], row["modality"])
        return render_template(
            "report.html",
            report_title=f"{label} analysis report",
            generated_at=created,
            clinician=f"{row['creator_name']} ({row['creator_role']})",
            modality=label, result=result,
            figure=figure,
            figure_label=("Grad-CAM++ overlay"
                          if row["modality"] != "ecg" else "12-lead ECG trace"),
            input_figure=input_figure,
            detail=row["detail"])
