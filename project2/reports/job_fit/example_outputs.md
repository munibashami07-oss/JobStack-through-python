# Job-fit example outputs

Real data: 300 postings from `data/transformed/jobs_final.json`. Only postings that state at least 3 skills are ranked, because a score based on fewer skills is not informative.

## Backend / cloud candidate (2 years)
Profile: skills ['Python', 'SQL', 'Git', 'Docker', 'AWS'], experience 2.0 years

```text
Job arbeitnow:data-platform-engineer-headoffice-onsite-hybrid-essen-198921 (Data Platform Engineer (f/m/d))
Fit score: 100.0 / 100 (strong match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 100.0% x weight 1.00 -> 3/3 required skills matched
Matched skills: AWS, Git, Python
Missing required: none
Missing preferred: none
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

```text
Job arbeitnow:senior-software-engineer-backend-data-infrastructure-munich-deu-291808 (Senior Software Engineer – Backend & Data Infrastructure)
Fit score: 80.0 / 100 (strong match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 80.0% x weight 1.00 -> 4/5 required skills matched
Matched skills: AWS, Docker, Python, SQL
Missing required: Django
Missing preferred: none
Learn next, in this order: 1. Django (required)
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

```text
Job arbeitnow:bachelors-masters-thesis-applied-ai-machine-learning-ai-agents-mwd-berlin-68691 (Bachelor's / Master's Thesis - Applied AI: Machine Learning & AI Agents)
Fit score: 66.7 / 100 (partial match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 66.7% x weight 1.00 -> 2/3 required skills matched
Matched skills: AWS, Python
Missing required: Pandas
Missing preferred: none
Learn next, in this order: 1. Pandas (required)
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

## Web developer (fresh graduate)
Profile: skills ['JavaScript', 'React', 'HTML', 'CSS', 'Node.js'], experience 0.0 years

```text
Job kaggle_pk:e15126eed2d2d0a7 (Full Stack Developer)
Fit score: 82.4 / 100 (strong match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 100.0% x weight 0.82 -> 3/3 required skills matched
  - experience: 0.0% x weight 0.18 -> 0 candidate years vs 1 required
Matched skills: JavaScript, Node.js, React
Missing required: none
Missing preferred: none
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

```text
Job arbeitnow:senior-customer-support-engineer-germany-325247 (Senior Customer Support Engineer)
Fit score: 66.7 / 100 (partial match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 66.7% x weight 1.00 -> 2/3 required skills matched
Matched skills: JavaScript, React
Missing required: Communication
Missing preferred: none
Learn next, in this order: 1. Communication (required)
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

```text
Job arbeitnow:full-stack-engineer-frontend-focused-nextjs-django-the-hague-284649 (Full Stack Engineer, Frontend-focused (Next.js + Django))
Fit score: 40.0 / 100 (partial match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 40.0% x weight 1.00 -> 2/5 required skills matched
Matched skills: JavaScript, React
Missing required: Django, Python, TypeScript
Missing preferred: none
Learn next, in this order: 1. Python (required); 2. TypeScript (required); 3. Django (required)
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

## Business / office candidate (3 years)
Profile: skills ['Excel', 'Communication', 'Teamwork'], experience 3.0 years

```text
Job arbeitnow:developeureuse-logiciel-c-custom-solutions-paris-418900 (Dévelopeur(euse) Logiciel C# - Custom Solutions F/H/X)
Fit score: 66.7 / 100 (partial match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 66.7% x weight 1.00 -> 2/3 required skills matched
Matched skills: Communication, Teamwork
Missing required: C#
Missing preferred: none
Learn next, in this order: 1. C# (required)
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

```text
Job arbeitnow:scientist-large-libraries-amsterdam-402474 (Scientist, Large Libraries)
Fit score: 66.7 / 100 (partial match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 66.7% x weight 1.00 -> 2/3 required skills matched
Matched skills: Communication, Teamwork
Missing required: Python
Missing preferred: none
Learn next, in this order: 1. Python (required)
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```

```text
Job arbeitnow:staff-product-manager-235537 (Staff Product Manager)
Fit score: 66.7 / 100 (partial match). Confidence: medium.
How it was built (weighted average of the components that have data; weights re-normalised):
  - required_skills: 66.7% x weight 1.00 -> 2/3 required skills matched
Matched skills: Communication, Teamwork
Missing required: Problem Solving
Missing preferred: none
Learn next, in this order: 1. Problem Solving (required)
Note: The job does not state required experience, so experience is not used in the score.
Interpretable fit indicator computed from the skills and experience written in the job posting. It is NOT a hiring decision and NOT a probability of being hired.
```
