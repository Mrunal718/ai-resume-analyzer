import re
import spacy
from skills_dict import SKILLS_DB

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")


def clean_text(text):
    """Lowercase, remove stop words, and lemmatize text."""
    doc = nlp(text.lower())
    cleaned_tokens = [
        token.lemma_ for token in doc
        if not token.is_stop and not token.is_punct and token.text.strip() != ""
    ]
    return " ".join(cleaned_tokens)


def extract_email(text):
    match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
    return match.group(0) if match else ""


def extract_phone(text):
    match = re.search(r'(?:\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}', text)
    return match.group(0) if match else ""


def extract_name(text):
    """Extract candidate name using spaCy PERSON entity or first line fallback."""
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    first_chunk = " ".join(lines[:3])
    doc = nlp(first_chunk)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    if lines and len(lines[0].split()) <= 4:
        return lines[0]
    return ""


def extract_skills(text):
    text_lower = text.lower()
    found_skills = set()
    for category, skills in SKILLS_DB.items():
        for skill in skills:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, text_lower):
                found_skills.add(skill)
    return ", ".join(sorted(found_skills))


def extract_section(text, keywords, stop_keywords):
    """Extract specific sections (Education, Experience, Projects) from resume."""
    lines = text.split('\n')
    capturing = False
    section_lines = []

    for line in lines:
        clean_line = line.strip().lower()
        if any(clean_line.startswith(k) or clean_line == k for k in keywords) and len(clean_line) < 40:
            capturing = True
            continue
        if capturing and any(clean_line.startswith(sk) or clean_line == sk for sk in stop_keywords) and len(clean_line) < 40:
            break
        if capturing and line.strip():
            section_lines.append(line.strip())

    return "\n".join(section_lines)


def parse_resume_nlp(text):
    all_headers = [
        "education", "academic", "qualification",
        "experience", "work experience", "employment", "work history", "internship",
        "project", "projects", "academic projects",
        "skill", "skills", "technical skills",
        "achievement", "achievements", "certification", "certifications",
        "summary", "objective", "about me", "declaration", "hobbies", "languages"
    ]

    edu_keys = ["education", "academic", "qualification"]
    exp_keys = ["experience", "work experience", "employment", "work history", "internship"]
    proj_keys = ["project", "projects", "academic projects"]

    return {
        "name": extract_name(text),
        "email": extract_email(text),
        "phone": extract_phone(text),
        "skills": extract_skills(text),
        "education": extract_section(text, edu_keys, [k for k in all_headers if k not in edu_keys]),
        "experience": extract_section(text, exp_keys, [k for k in all_headers if k not in exp_keys]),
        "projects": extract_section(text, proj_keys, [k for k in all_headers if k not in proj_keys]),
        "cleaned_text": clean_text(text)
    }