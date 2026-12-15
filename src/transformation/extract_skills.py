"""Step 2: Simple Skill Extraction.

JobStack - Person 2 (Data Transformation and Skill Intelligence).
This module extracts skills from cleaned job descriptions:
1. Defines a dictionary of technical, business and soft skills (with aliases).
2. Uses whole-word matching so 'Java' does not match inside 'JavaScript'; searches title, tags and description.
3. Adds an 'extracted_skills' column with a list of matched skills (or [] if none found).
4. Updates and saves the dataset in data/transformed/.
"""

import json
import pathlib
import re
from typing import Optional

import pandas as pd

# 1. Skill Dictionary

# Canonical skill name -> search keywords / variations (all matched as whole words,
# case-insensitive). Only concrete skills/tools are listed: generic role words such as
# "backend", "software" or "office" are deliberately NOT skills, because they would
# create false matches ("Office Clerical Assistant" must stay []).
SKILL_DICTIONARY = {
    # Core programming languages
    "Python": ["python"],
    "SQL": ["sql"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "C++": ["c++"],
    "C#": ["c#"],
    "PHP": ["php"],
    "Go": ["golang"],
    "Rust": ["rust"],
    "Ruby": ["ruby", "ruby on rails"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    "R": ["r programming", "r language"],
    ".NET": [".net", "dotnet", "asp.net"],

    # Web / frontend
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "Bootstrap": ["bootstrap"],
    "jQuery": ["jquery"],
    "Angular": ["angular", "angularjs"],
    "Vue": ["vue", "vue.js", "vuejs"],
    "Next.js": ["next.js", "nextjs"],
    "WordPress": ["wordpress"],
    "Shopify": ["shopify"],
    "Magento": ["magento"],
    "UI/UX": ["ui/ux", "ux design", "ui design", "user experience"],
    "Figma": ["figma"],

    # Frameworks & Libraries
    "React": ["react", "reactjs", "react.js"],
    "React Native": ["react native"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Node.js": ["node.js", "nodejs"],
    "FastAPI": ["fastapi"],
    "Django": ["django"],
    "Flask": ["flask"],
    "Spring": ["spring boot", "spring framework"],
    "Laravel": ["laravel"],
    "Flutter": ["flutter"],
    "REST API": ["rest api", "restful", "rest apis"],

    # Data / AI
    "Machine Learning": ["machine learning", "ml models"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "Data Analysis": ["data analysis", "data analytics", "datenanalyse"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Spark": ["apache spark", "pyspark"],

    # Databases
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb"],
    "Firebase": ["firebase"],
    "Redis": ["redis"],

    # Tools, Platforms & Data
    "Excel": ["excel", "ms excel", "microsoft excel"],
    "Google Sheets": ["google sheets"],
    "Microsoft Office": ["ms office", "microsoft office", "ms word", "powerpoint"],
    "Git": ["git", "github", "gitlab"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "Google Cloud": ["google cloud", "gcp"],
    "Linux": ["linux"],
    "CI/CD": ["ci/cd", "jenkins", "github actions"],
    "Jira": ["jira"],
    "QuickBooks": ["quickbooks"],
    "AutoCAD": ["autocad"],

    # Design & content
    "Photoshop": ["photoshop"],
    "Illustrator": ["illustrator"],
    "Graphic Design": ["graphic design", "graphic designer"],
    "Video Editing": ["video editing", "premiere pro", "after effects"],
    "Copywriting": ["copywriting", "copywriter", "content writing"],

    # Business functions (needed because many postings are non-technical)
    "SEO": ["seo", "search engine optimization"],
    "Digital Marketing": ["digital marketing", "google ads", "facebook ads"],
    "Social Media": ["social media"],
    "Sales": ["sales", "inside sales", "b2b sales", "vertrieb"],
    "Lead Generation": ["lead generation", "cold calling"],
    "CRM": ["crm", "salesforce", "hubspot"],
    "Customer Service": ["customer service", "customer support", "kundenservice", "customer success"],
    "Recruitment": ["recruitment", "recruiting", "talent acquisition", "recruiter"],
    "Accounting": ["accounting", "bookkeeping", "buchhaltung", "accounts payable"],
    "Data Entry": ["data entry"],
    "Project Management": ["project management", "projektmanagement", "scrum", "agile"],
    "Product Management": ["product management"],
    "Business Development": ["business development"],
    "Negotiation": ["negotiation", "negotiating"],
    "Presentation": ["presentation skills", "public speaking"],
    "Leadership": ["leadership", "team lead", "team management"],
    "Teaching": ["teaching", "lesson planning", "curriculum"],

    # Soft skills & Methodologies
    "Communication": ["communication", "communicating", "verbal communication", "kommunikationsfähigkeit"],
    "Teamwork": ["teamwork", "team player", "collaboration", "teamfähigkeit"],
    "Problem Solving": ["problem solving", "analytical skills", "problem-solving"],
    "Time Management": ["time management"],
}

# Aliases that need a stricter pattern than "whole word".
# Reason: "excel" is also a verb ("excel in this role"); "js" must not match inside
# "Node.js" / "React.js" (those are their own skills).
SPECIAL_PATTERNS = {
    ("Excel", "excel"): r"(?<!\w)excel(?!\s+(?:in|at|as|under|with a|your|and grow)\b)(?!\w)",
    ("JavaScript", "js"): r"(?<![\w.])js(?!\w)",
}

# How much we trust a match, by where it was found.
FIELD_CONFIDENCE = {"title": "high", "tags": "high", "description": "medium"}


def _alias_pattern(canonical_name: str, alias: str) -> str:
    special = SPECIAL_PATTERNS.get((canonical_name, alias))
    if special:
        return special
    # (?<!\w) / (?!\w): whole-word match so 'java' does not match inside 'javascript'.
    return r"(?<!\w)" + re.escape(alias.lower()) + r"(?!\w)"


# Compile once (the function runs for every posting).
_COMPILED = [
    (canonical, alias, re.compile(_alias_pattern(canonical, alias)))
    for canonical, aliases in SKILL_DICTIONARY.items()
    for alias in aliases
]



# 2. Skill Extraction Functions


def extract_skills_from_text(text: Optional[str]) -> list[str]:
    """Search for skills from SKILL_DICTIONARY in a text string.

    Returns a sorted list of matched canonical skill names, or [] if none found.
    Case-insensitive, whole-word matching; never invents skills.

    Example:
        >>> extract_skills_from_text("We need Python, SQL, and teamwork skills.")
        ['Python', 'SQL', 'Teamwork']
    """
    if text is None or not isinstance(text, str):
        return []

    text_lower = text.strip().lower()
    if not text_lower:
        return []

    found = {canonical for canonical, _alias, rx in _COMPILED if rx.search(text_lower)}
    return sorted(found)


def extract_skills_with_evidence(fields: dict) -> list[dict]:
    """Extract skills from several fields and keep the evidence for each one.

    Parameters:
        fields: mapping of field name -> text, e.g.
                {"title": "...", "tags": "...", "description": "..."}.
                Earlier fields win when a skill appears in more than one field.

    Returns:
        List of {"skill", "field", "matched", "method", "confidence"}, sorted by skill.
        A skill found in title/tags is 'high' confidence; description only is 'medium'.
    """
    evidence: dict[str, dict] = {}
    for field, text in fields.items():
        if not isinstance(text, str) or not text.strip():
            continue
        text_lower = text.strip().lower()
        for canonical, alias, rx in _COMPILED:
            if canonical in evidence:
                continue
            if rx.search(text_lower):
                evidence[canonical] = {
                    "skill": canonical,
                    "field": field,
                    "matched": alias,
                    "method": "dictionary_match",
                    "confidence": FIELD_CONFIDENCE.get(field, "medium"),
                }
    return [evidence[k] for k in sorted(evidence)]


# 3. DataFrame Pipeline


def _row_fields(row: pd.Series, description_col: str) -> dict:
    """Fields searched for one posting: title first (strongest), then tags, then description."""
    fields = {}
    for name, col in (("title", "title"), ("tags", "tags"), ("description", description_col)):
        if col in row.index and isinstance(row[col], str):
            fields[name] = row[col]
    return fields


def add_extracted_skills_column(
    df: pd.DataFrame,
    description_col: str = "cleaned_description",
    include_evidence: bool = False,
) -> pd.DataFrame:
    """Add the 'extracted_skills' column (and optionally 'skill_evidence').

    Skills are searched in title, tags and the description, so short descriptions
    (e.g. the Kaggle Pakistan rows) still get skills when the title/tags name them.

    Parameters:
        df: DataFrame containing job postings.
        description_col: Column to search (defaults to 'cleaned_description',
                         falls back to 'description' if cleaned is absent).
        include_evidence: if True also add 'skill_evidence' (list of dicts with field,
                          matched keyword, method and confidence). Off by default so
                          downstream loaders see the same columns as before.
    """
    df = df.copy()

    target_col = description_col if description_col in df.columns else "description"
    if target_col not in df.columns:
        raise KeyError("Neither 'cleaned_description' nor 'description' found in DataFrame.")

    print(f"Extracting skills using columns: title, tags, '{target_col}'...")

    evidence = df.apply(lambda r: extract_skills_with_evidence(_row_fields(r, target_col)), axis=1)
    df["extracted_skills"] = evidence.apply(lambda ev: [e["skill"] for e in ev])
    if include_evidence:
        df["skill_evidence"] = evidence

    return df


# 4. File I/O Helpers

def load_cleaned_dataset(filepath: Optional[str] = None) -> pd.DataFrame:
    """Load the cleaned dataset produced in Step 1.

    Defaults to 'data/transformed/jobs_cleaned.json'.
    """
    if filepath is not None:
        path = pathlib.Path(filepath)
    else:
        path = pathlib.Path("data/transformed/jobs_cleaned.json")

    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{path}'. "
            "Please run Step 1 first: python -m src.transformation.clean_data"
        )

    print(f"Loading cleaned dataset from: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(data)
    print(f"Loaded {len(df)} postings.")
    return df


def save_transformed_with_skills(
    df: pd.DataFrame, output_dir: str = "data/transformed"
) -> None:
    """Save the updated dataset containing 'extracted_skills' into data/transformed/."""
    out_dir = pathlib.Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_file = out_dir / "jobs_cleaned.json"
    csv_file = out_dir / "jobs_cleaned.csv"
    with_skills_json = out_dir / "jobs_with_skills.json"
    with_skills_csv = out_dir / "jobs_with_skills.csv"

    # Convert to records dict for JSON
    records = df.to_dict(orient="records")

    # Update jobs_cleaned.json and jobs_with_skills.json
    content_json = json.dumps(records, ensure_ascii=False, indent=2)
    json_file.write_text(content_json, encoding="utf-8")
    with_skills_json.write_text(content_json, encoding="utf-8")
    print(f"Saved updated JSON to: {json_file} (and {with_skills_json.name})")

    # Save to CSV
    df.to_csv(csv_file, index=False, encoding="utf-8")
    df.to_csv(with_skills_csv, index=False, encoding="utf-8")
    print(f"Saved updated CSV to: {csv_file} (and {with_skills_csv.name})")


def main():
    """Run Step 2 skill extraction and display sample results."""
    print("=" * 60)
    print("JobStack - Person 2: Step 2 Skill Extraction")
    print("=" * 60)

    # 1. Load Step 1 cleaned data
    df = load_cleaned_dataset()

    # 2. Extract skills
    df_with_skills = add_extracted_skills_column(df)

    # 3. Save updated data
    save_transformed_with_skills(df_with_skills)

    # 4. Show summary statistics
    skills_series = df_with_skills["extracted_skills"]
    total_postings = len(df_with_skills)
    postings_with_skills = (skills_series.apply(len) > 0).sum()
    postings_without_skills = total_postings - postings_with_skills

    print("\n" + "=" * 60)
    print("Skill Extraction Summary:")
    print("=" * 60)
    print(f"Total postings: {total_postings}")
    print(f"Postings with at least 1 skill: {postings_with_skills} ({postings_with_skills / total_postings * 100:.1f}%)")
    print(f"Postings with 0 skills: {postings_without_skills} ({postings_without_skills / total_postings * 100:.1f}%)")

    # Count frequencies of each extracted skill
    all_extracted = [skill for sublist in skills_series for skill in sublist]
    skill_counts = pd.Series(all_extracted).value_counts().head(10)
    print("\nTop 10 Most Frequent Extracted Skills:")
    for skill, count in skill_counts.items():
        print(f"  - {skill:15} : {count} postings")

    # Show a few sample before-and-after records
    print("\nSample Before-and-After Extractions:")
    samples = df_with_skills[["title", "extracted_skills"]].head(6)
    for idx, row in samples.iterrows():
        print(f"  [{row['title']}] -> {row['extracted_skills']}")

    print("\nStep 2 completed successfully.")


if __name__ == "__main__":
    main()
