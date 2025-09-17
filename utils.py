import re
import numpy as np

SKILL_KEYWORDS = [
    # example skill lexicon - extend with domain specific skills
    "python",
    "flask",
    "django",
    "sql",
    "postgres",
    "mysql",
    "mongodb",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "react",
    "nodejs",
    "express",
    "machine learning",
    "tensorflow",
    "pytorch",
    "rest api",
    "api",
    "linux",
    "java",
    "c++",
    "javascript",
    "css",
    "html",
]

EDU_KEYWORDS = {
    "phd": 4,
    "ms": 3,
    "m.s.": 3,
    "msc": 3,
    "btech": 2,
    "be": 2,
    "b.sc": 2,
    "bachelor": 2,
    "bca": 1,
    "diploma": 1,
    "fresher": 0,
}


def extract_years_experience(text):
    """
    Simple regex to find patterns like '5 years', '3 yrs', '10+ years'
    Returns max years found (or 0 if none)
    """
    text_lower = text.lower()
    patterns = [r"(\d{1,2})\+?\s*years?", r"(\d{1,2})\s*yrs?", r"(\d{1,2})\+?\s*yrs?"]
    years = []
    for p in patterns:
        for m in re.findall(p, text_lower):
            try:
                years.append(int(m))
            except:
                pass
    return max(years) if years else 0


def extract_education_level(text):
    text_lower = text.lower()
    for key, score in EDU_KEYWORDS.items():
        if key in text_lower:
            return score
    return 0


def extract_skills(text, lexicon=SKILL_KEYWORDS):
    text_lower = text.lower()
    found = []
    for s in lexicon:
        if s in text_lower:
            found.append(s)
    return list(set(found))


def skill_match_fraction(resume_skills, job_description, lexicon=SKILL_KEYWORDS):
    """
    Compute fraction of required skills (from job_description) present in resume_skills.
    We'll extract skill keywords mentioned in job_description as 'required'.
    """
    jd = job_description.lower()
    required = [s for s in lexicon if s in jd]
    if not required:
        return 0.0
    matched = [s for s in required if s in resume_skills]
    return len(matched) / len(required)


def prepare_feature_row(resume_text, job_description):
    """
    Return basic numeric features:
    - years_experience
    - education_level (mapped)
    - skill_match_fraction
    Also return combined_text for TF-IDF (resume + job)
    """
    yrs = extract_years_experience(resume_text)
    edu = extract_education_level(resume_text)
    skills = extract_skills(resume_text)
    skill_frac = skill_match_fraction(skills, job_description)
    combined_text = resume_text + " " + job_description
    return {
        "years_experience": yrs,
        "education_level": edu,
        "skill_match_fraction": skill_frac,
        "combined_text": combined_text,
    }
