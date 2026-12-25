import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analyzer import analyse, extract_skills


def test_extract_skills_finds_aliases():
    skills = extract_skills("I use Python, PowerBI, sklearn and MySQL daily.")
    assert "Python" in skills
    assert "Power BI" in skills
    assert "scikit-learn" in skills
    assert "MySQL" in skills


def test_strong_match_scores_higher_than_weak_match():
    resume = (
        "Summary: Data analyst skilled in Python, SQL, Pandas, Excel and Power BI. "
        "Projects: built dashboards and machine learning models with scikit-learn. "
        "Education: MCA. Improved reporting speed by 40 percent for 5000 records."
    )
    good_job = (
        "We need a data analyst with Python, SQL, Pandas, Excel, Power BI dashboards, "
        "data visualization and machine learning using scikit-learn for our Mumbai team."
    )
    weak_job = (
        "We need a Selenium automation testing engineer with Java, Docker, AWS, "
        "Kubernetes-style deployment, React and Node.js experience for web products."
    )
    assert analyse(resume, good_job)["final_score"] > analyse(resume, weak_job)["final_score"]


def test_missing_skills_are_reported():
    resume = "Python developer with Flask and SQL experience building web projects for college and internships."
    job = "Looking for a Python developer with Flask, SQL, Docker and AWS experience to deploy production APIs."
    report = analyse(resume, job)
    assert "Docker" in report["missing_skills"]
    assert "Python" in report["matched_skills"]
