"""HTTP routes for the MedNexus web platform."""
from __future__ import annotations

import os
from datetime import datetime

from flask import (current_app, flash, redirect, render_template, request,
                   send_from_directory, session, url_for)

from . import inference
from .auth import authenticate, current_user, login_required, role_required
from .db import connect

IMAGING_TASKS = {
    "xray": "Chest X-ray",
    "ct": "Abdominal CT",
    "mri": "Brain MRI",
    "mra": "Brain MRA volume",
}

# Tasks that accept a single uploaded image. The MRA model consumes a
# three-dimensional volume, so it is not part of the upload flow.
UPLOAD_TASKS = {key: IMAGING_TASKS[key] for key in ("xray", "ct", "mri")}


def register_routes(app) -> None:
    db_path = app.config["DB_PATH"]

    def unread_message_count(user_id: int) -> int:
        conn = connect(db_path)
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM messages"
                " WHERE recipient_id = ? AND read_at IS NULL",
                (user_id,)).fetchone()[0]
        finally:
            conn.close()

    @app.context_processor
    def inject_user():
        user = current_user()
        unread = unread_message_count(user["id"]) if user else 0
        return {"user": user, "unread_messages": unread}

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

    @app.route("/dashboard")
    @login_required
    def dashboard():
        conn = connect(db_path)
        try:
            counts = {
                "patients": conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0],
                "doctors": conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0],
                "appointments": conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0],
                "scheduled": conn.execute(
                    "SELECT COUNT(*) FROM appointments WHERE status = 'scheduled'"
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
    @login_required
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

    @app.route("/appointments")
    @login_required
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

    @app.route("/analysis/ecg")
    @role_required("admin", "doctor")
    def ecg_analysis():
        result = inference.ecg_analysis()
        return render_template("ecg_analysis.html", result=result)

    @app.route("/analysis/imaging")
    @role_required("admin", "doctor")
    def imaging_analysis():
        task = request.args.get("task", "xray")
        if task not in IMAGING_TASKS:
            task = "xray"
        index = request.args.get("index", default=0, type=int)
        result = inference.imaging_analysis(task, index)
        return render_template("imaging.html", result=result, task=task,
                               task_label=IMAGING_TASKS[task], tasks=IMAGING_TASKS,
                               upload_tasks=UPLOAD_TASKS)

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
        result["input_image"] = url_for("imaging_upload_figure",
                                        name=result.pop("input_file"))
        result["overlay_image"] = url_for("imaging_upload_figure",
                                          name=result.pop("overlay_file"))
        # Persist the outcome so a formatted report can be generated for it.
        session["last_upload_result"] = {
            "task": task,
            "task_label": IMAGING_TASKS[task],
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "uncertainty_entropy": result["uncertainty_entropy"],
            "probabilities": result["probabilities"],
            "input_image": result["input_image"],
            "overlay_image": result["overlay_image"],
        }
        builtin = inference.imaging_analysis(task, 0)
        return render_template("imaging.html", result=builtin, task=task,
                               task_label=IMAGING_TASKS[task], tasks=IMAGING_TASKS,
                               upload_tasks=UPLOAD_TASKS, upload_result=result)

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
            others = conn.execute(
                "SELECT * FROM users WHERE id != ? ORDER BY display_name",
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
            if other is None or other["id"] == me["id"]:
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
    @role_required("admin", "doctor")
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
    @role_required("admin", "doctor")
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
    @role_required("admin", "doctor")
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
