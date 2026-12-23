import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Standard ATS sections to check
REQUIRED_SECTIONS = ["skills", "education", "experience", "projects"]


def calculate_resume_score(parsed_data, raw_text):
    """
    Calculate resume score out of 100 using weights:
    - Skills: 40
    - Experience: 20
    - Education: 1
    - Projects: 15
    - Formatting & Sections: 10
    """
    skills = parsed_data.get("skills", [])
    experience = parsed_data.get("experience", "").strip()
    education = parsed_data.get("education", "").strip()
    projects = parsed_data.get("projects", "").strip()
    email = parsed_data.get("email", "").strip()
    phone = parsed_data.get("phone", "").strip()

    # 1. Skills (max 40) - 8+ skills gets full marks
    skill_count = len(skills) if isinstance(skills, list) else len(
        [s.strip() for s in str(skills).split(",") if s.strip()]
    )
    skills_score = min(40, int((skill_count / 8) * 40)) if skill_count > 0 else 0

    # 2. Experience (max 20)
    exp_words = len(experience.split())
    if exp_words >= 30:
        experience_score = 20
    elif exp_words >= 10:
        experience_score = 14
    elif exp_words > 0:
        experience_score = 8
    else:
        experience_score = 0

    # 3. Education (max 15)
    edu_words = len(education.split())
    if edu_words >= 10:
        education_score = 15
    elif edu_words > 0:
        education_score = 10
    else:
        education_score = 0

    # 4. Projects (max 15)
    proj_words = len(projects.split())
    if proj_words >= 25:
        projects_score = 15
    elif proj_words >= 8:
        projects_score = 10
    elif proj_words > 0:
        projects_score = 6
    else:
        projects_score = 0

    # 5. Formatting & Sections (max 10)
    text_lower = (raw_text or "").lower()
    formatting_score = 0
    if email:
        formatting_score += 2
    if phone:
        formatting_score += 2
    found_sections = sum(1 for sec in REQUIRED_SECTIONS if sec in text_lower)
    formatting_score += min(6, int((found_sections / len(REQUIRED_SECTIONS)) * 6))

    total_score = (
        skills_score
        + experience_score
        + education_score
        + projects_score
        + formatting_score
    )

    return {
        "total": total_score,
        "breakdown": {
            "skills": {"score": skills_score, "max": 40},
            "experience": {"score": experience_score, "max": 20},
            "education": {"score": education_score, "max": 15},
            "projects": {"score": projects_score, "max": 15},
            "formatting": {"score": formatting_score, "max": 10},
        },
    }


def run_ats_check(parsed_data, raw_text):
    """
    Check for missing sections, length issues, and missing contact info.
    """
    issues = []
    tips = []
    text_lower = (raw_text or "").lower()
    word_count = len((raw_text or "").split())

    # Length check
    if word_count < 150:
        issues.append(f"Resume is too short ({word_count} words). Aim for 250–600 words.")
    elif word_count > 1000:
        issues.append(f"Resume is too long ({word_count} words). Try keeping it concise (1–2 pages).")
    else:
        tips.append(f"Good resume length ({word_count} words).")

    # Missing sections check
    missing_sections = []
    for sec in REQUIRED_SECTIONS:
        if sec not in text_lower:
            missing_sections.append(sec.title())
    if missing_sections:
        issues.append(f"Missing standard ATS section(s): {', '.join(missing_sections)}.")
    else:
        tips.append("All core sections (Skills, Education, Experience, Projects) are present.")

    # Contact info check
    if not parsed_data.get("email"):
        issues.append("Email address not detected.")
    if not parsed_data.get("phone"):
        issues.append("Phone number not detected.")

    return {
        "word_count": word_count,
        "issues": issues,
        "tips": tips,
    }


def _normalize_skills(skills_input):
    """Convert list or comma-separated string of skills into a clean lowercase set."""
    if isinstance(skills_input, list):
        return {s.strip().lower(): s.strip() for s in skills_input if s.strip()}
    return {
        s.strip().lower(): s.strip()
        for s in str(skills_input or "").split(",")
        if s.strip()
    }


def recommend_jobs(resume_text, resume_skills, jobs, top_n=10):
    """
    Rank jobs using TF-IDF + Cosine Similarity and calculate skill gap.
    jobs is a list of dicts: {id, title, company, description, skills, location}
    """
    if not jobs:
        return []

    # Prepare documents for TF-IDF (index 0 = resume, rest = jobs)
    corpus = [resume_text or ""] + [
        f"{j['title']} {j['description']} {j.get('skills', '')}" for j in jobs
    ]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    resume_skill_map = _normalize_skills(resume_skills)
    resume_skill_keys = set(resume_skill_map.keys())

    results = []
    for idx, job in enumerate(jobs):
        job_skill_map = _normalize_skills(job.get("skills", ""))
        job_skill_keys = set(job_skill_map.keys())

        matched_keys = sorted(resume_skill_keys & job_skill_keys)
        missing_keys = sorted(job_skill_keys - resume_skill_keys)

        matched_skills = [job_skill_map[k] for k in matched_keys]
        missing_skills = [job_skill_map[k] for k in missing_keys]

        # Combine TF-IDF similarity (50%) + skill overlap (50%) for a balanced match %
        tfidf_score = float(similarities[idx]) * 100
        skill_overlap = (
            (len(matched_keys) / len(job_skill_keys)) * 100 if job_skill_keys else 0
        )
        match_pct = round(min(99, (0.5 * tfidf_score) + (0.5 * skill_overlap)), 1)

        # Build human-readable suggestion
        if missing_skills:
            top_missing = ", ".join(missing_skills[:3])
            suggestion = f"Add {top_missing} to improve your match."
        else:
            suggestion = "Great fit! Your resume covers all key required skills."

        results.append({
            "id": job["id"],
            "title": job["title"],
            "company": job["company"],
            "location": job.get("location", "Remote / India"),
            "description": job["description"],
            "match_pct": match_pct,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "suggestion": suggestion,
        })

    # Sort highest match % first
    results.sort(key=lambda x: x["match_pct"], reverse=True)
    return results[:top_n]