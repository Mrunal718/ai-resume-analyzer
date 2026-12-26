import os
from urllib.parse import quote
import io
from flask import send_file
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from models import db, User, Resume
from parser import extract_text_from_file
from nlp_extractor import parse_resume_nlp
from scorer import calculate_resume_score, run_ats_check, recommend_jobs
from seed_jobs import SAMPLE_JOBS

app = Flask(__name__)
app.secret_key = "your_secret_key_here"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///resume_analyzer.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"pdf", "docx"}
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
db.init_app(app)

with app.app_context():
    db.create_all()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def home():
    total_jobs = len(SAMPLE_JOBS)
    total_resumes = Resume.query.count()
    return render_template("index.html", total_jobs=total_jobs, total_resumes=total_resumes)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        password = request.form.get("password")

        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash("Email is already registered. Please login.")
            return redirect(url_for("signup"))

        hashed_password = generate_password_hash(password)
        new_user = User(name=name, email=email, password_hash=hashed_password)
        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful! Please login.")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            session["user_id"] = user.id
            session["user_name"] = user.name
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid email or password.")
            return redirect(url_for("login"))

    return render_template("login.html")

@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not email or not new_password or not confirm_password:
            flash("Please fill in all fields.", "danger")
            return redirect(url_for("forgot_password"))

        if new_password != confirm_password:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("forgot_password"))

        user = User.query.filter_by(email=email).first()
        if not user:
            flash("No account found with that email.", "danger")
            return redirect(url_for("forgot_password"))

        user.password_hash = generate_password_hash(new_password)
        db.session.commit()

        flash("Password reset successfully! Please login with your new password.", "success")
        return redirect(url_for("login"))

    return render_template("forgot_password.html")

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        if "resume" not in request.files:
            flash("Please select a file.")
            return redirect(url_for("dashboard"))

        file = request.files["resume"]
        if file.filename == "":
            flash("Please select a file.")
            return redirect(url_for("dashboard"))

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            extracted_text = extract_text_from_file(filepath)

            new_resume = Resume(
                filename=filename,
                extracted_text=extracted_text,
                user_id=session["user_id"]
            )
            db.session.add(new_resume)
            db.session.commit()

            parsed_data = parse_resume_nlp(extracted_text)
            session["parsed_data"] = parsed_data
            session["raw_text"] = extracted_text

            flash("Resume uploaded and parsed successfully!")
            return render_template("parsed_resume.html", parsed=parsed_data)
        else:
            flash("Only PDF and DOCX files are allowed.")

    return render_template("dashboard.html", user_name=session["user_name"])


@app.route("/save-parsed", methods=["POST"])
def save_parsed():
    if "user_id" not in session:
        return redirect(url_for("login"))

    updated_data = {
        "name": request.form.get("name", ""),
        "email": request.form.get("email", ""),
        "phone": request.form.get("phone", ""),
        "skills": request.form.get("skills", ""),
        "education": request.form.get("education", ""),
        "experience": request.form.get("experience", ""),
        "projects": request.form.get("projects", ""),
        "cleaned_text": session.get("parsed_data", {}).get("cleaned_text", "")
    }
    session["parsed_data"] = updated_data

    flash("Parsed resume details saved successfully!")
    return redirect(url_for("recommendations"))


@app.route("/recommendations")
def recommendations():
    if "user_id" not in session:
        return redirect(url_for("login"))

    parsed_data = session.get("parsed_data")
    if not parsed_data:
        flash("Please upload a resume first to see your score and job matches.")
        return redirect(url_for("dashboard"))

    raw_text = session.get("raw_text", "")
    resume_skills = parsed_data.get("skills", "")

    # 1. Resume Score (out of 100)
    score = calculate_resume_score(parsed_data, raw_text)

    # 2. ATS Check
    ats = run_ats_check(parsed_data, raw_text)

    # 3. Prepare job list with IDs
    jobs_with_ids = [
        {**job, "id": idx + 1} for idx, job in enumerate(SAMPLE_JOBS)
    ]

    # 4. TF-IDF + Cosine Similarity Recommendations
    recommended = recommend_jobs(raw_text, resume_skills, jobs_with_ids, top_n=10)

    # 5. Live Job Openings based on extracted skills
    skill_list = [s.strip() for s in resume_skills.replace("\n", ",").split(",") if s.strip()]
    top_skills = skill_list[:3] if skill_list else ["Software Developer"]
    query_text = " ".join(top_skills)
    encoded_query = quote(query_text)
    naukri_slug = "-".join([s.lower().replace(" ", "-") for s in top_skills])

    live_job_links = {
        "query": query_text,
        "skills_used": top_skills,
        "linkedin": f"https://www.linkedin.com/jobs/search/?keywords={encoded_query}&location=India",
        "naukri": f"https://www.naukri.com/{naukri_slug}-jobs",
        "indeed": f"https://in.indeed.com/jobs?q={encoded_query}&l=India"
    }

    # Add direct LinkedIn search link to each recommended job card
    for job in recommended:
        job_query = quote(f"{job['title']} {' '.join(top_skills[:2])}")
        job["live_url"] = f"https://www.linkedin.com/jobs/search/?keywords={job_query}&location=India"

    return render_template(
        "recommendations.html",
        score=score,
        ats=ats,
        jobs=recommended,
        live_job_links=live_job_links
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/admin")
def admin():
    if "user_id" not in session:
        return redirect(url_for("login"))

    total_users = User.query.count()
    total_resumes = Resume.query.count()

    return render_template(
        "admin.html",
        total_users=total_users,
        total_resumes=total_resumes,
        jobs=SAMPLE_JOBS
    )


@app.route("/admin/add-job", methods=["POST"])
def admin_add_job():
    if "user_id" not in session:
        return redirect(url_for("login"))

    new_job = {
        "title": request.form.get("title", "").strip(),
        "company": request.form.get("company", "").strip(),
        "location": request.form.get("location", "").strip(),
        "skills": request.form.get("skills", "").strip(),
        "description": request.form.get("description", "").strip(),
    }
    SAMPLE_JOBS.append(new_job)
    flash("New job added successfully!")
    return redirect(url_for("admin"))


@app.route("/admin/delete-job/<int:job_index>", methods=["POST"])
def admin_delete_job(job_index):
    if "user_id" not in session:
        return redirect(url_for("login"))

    if 0 <= job_index < len(SAMPLE_JOBS):
        SAMPLE_JOBS.pop(job_index)
        flash("Job deleted successfully!")
    return redirect(url_for("admin"))
@app.route("/download-report")
def download_report():
    if "user_id" not in session:
        return redirect(url_for("login"))

    parsed_data = session.get("parsed_data")
    if not parsed_data:
        flash("Please upload a resume first.")
        return redirect(url_for("dashboard"))

    raw_text = session.get("raw_text", "")
    score = calculate_resume_score(parsed_data, raw_text)
    ats = run_ats_check(parsed_data, raw_text)
    jobs_with_ids = [{**job, "id": idx + 1} for idx, job in enumerate(SAMPLE_JOBS)]
    recommended = recommend_jobs(raw_text, parsed_data.get("skills", ""), jobs_with_ids, top_n=5)

    buffer = io.BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - 50

    p.setFont("Helvetica-Bold", 18)
    p.drawString(50, y, "AI Resume Analyzer - Report")
    y -= 25

    p.setFont("Helvetica", 11)
    p.drawString(50, y, f"Candidate: {parsed_data.get('name', 'N/A')}  |  Email: {parsed_data.get('email', 'N/A')}")
    y -= 30

    p.setFont("Helvetica-Bold", 14)
    p.drawString(50, y, f"Overall Resume Score: {score['total']} / 100")
    y -= 20

    p.setFont("Helvetica", 11)
    for name, item in score["breakdown"].items():
        p.drawString(70, y, f"- {name.title()}: {item['score']} / {item['max']}")
        y -= 16

    y -= 15
    p.setFont("Helvetica-Bold", 14)
    p.drawString(50, y, f"ATS Check ({ats['word_count']} words)")
    y -= 20

    p.setFont("Helvetica", 10)
    for issue in ats["issues"]:
        p.drawString(70, y, f"[!] {issue}")
        y -= 15
    for tip in ats["tips"]:
        p.drawString(70, y, f"[OK] {tip}")
        y -= 15

    y -= 15
    p.setFont("Helvetica-Bold", 14)
    p.drawString(50, y, "Top 5 Job Recommendations")
    y -= 20

    for job in recommended:
        if y < 80:
            p.showPage()
            y = height - 50
        p.setFont("Helvetica-Bold", 11)
        p.drawString(60, y, f"{job['title']} at {job['company']} ({job['match_pct']}% Match)")
        y -= 14
        p.setFont("Helvetica", 10)
        p.drawString(75, y, f"Suggestion: {job['suggestion']}")
        y -= 22

    p.save()
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name="resume_analysis_report.pdf",
        mimetype="application/pdf"
    )
if __name__ == "__main__":
    app.run(debug=True)