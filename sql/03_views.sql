CREATE VIEW v_postings_flat AS -- we create a virtual table here with "view" that takes data from different table 
SELECT p.posting_pk, p.source, p.source_posting_id, p.title, p.standardized_title,   -- postings , companies , locations 
       c.company_name, l.city, l.country, p.category, p.experience,
       p.employment_type, p.work_mode, p.posted_at, p.language
FROM postings p  --main table
LEFT JOIN companies c ON c.company_id  = p.company_id  --left join , mean keep all postings , even if company / locations are missing 
LEFT JOIN locations l ON l.location_id = p.location_id; --one view table complete  "v_postings_flat" 
--instead of separately querying postings, companies, and locations, you can get everything from v_postings_flat.

CREATE VIEW v_posting_skills_flat AS
SELECT ps.posting_pk, s.canonical_name AS skill, ps.extraction_method, ps.evidence --renames canonical_name to skill 
FROM posting_skills ps
JOIN skills s ON s.skill_id = ps.skill_id;

CREATE VIEW v_skill_counts AS
SELECT s.canonical_name AS skill, COUNT(*) AS n_postings --COUNT(*) → Counts matching rows.
FROM posting_skills ps  
JOIN skills s ON s.skill_id = ps.skill_id
GROUP BY s.canonical_name; --Groups rows by skill.
