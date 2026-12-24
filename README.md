# AI Resume Analyzer

A Flask-based web application that parses resumes (PDF/DOCX), extracts structured details using NLP (spaCy & regex), scores resumes out of 100, performs ATS compatibility checks, recommends matching jobs using TF-IDF & Cosine Similarity, and generates downloadable PDF reports.

## Features
- *User Authentication:* Secure signup/login with hashed passwords and session management.
- *Resume Parsing:* Upload PDF/DOCX resumes and extract Name, Email, Phone, Skills, Education, Experience, and Projects.
- *Resume Scoring & ATS Check:* Section-wise score breakdown (Skills, Experience, Education, Projects, Formatting) and ATS compatibility tips.
- *Job Recommendations:* TF-IDF + Cosine Similarity matching with matched/missing skill chips and suggestions.
- *Admin Panel:* View stats (total users, uploaded resumes, active jobs) and add/delete job listings.
- *Downloadable PDF Report:* Export analysis results as a formatted PDF using ReportLab.

## Tech Stack
- *Backend:* Python, Flask, SQLAlchemy (SQLite)
- *NLP & ML:* spaCy, scikit-learn (TF-IDF, Cosine Similarity), Regex
- *PDF Generation:* ReportLab
- *Frontend:* HTML, CSS, Jinja2

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone https://github.com/Mrunal718/ai-resume-analyzer.git
   cd ai-resume-analyzer