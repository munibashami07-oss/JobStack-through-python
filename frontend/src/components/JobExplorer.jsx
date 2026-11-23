import React, { useState, useMemo, useEffect, useRef, useCallback } from 'react';
import { JOBS, BASE_DATA } from './jobstackData.js';

export default function JobExplorer({ onSelectJob }) {
  const [query, setQuery] = useState('');
  const [location, setLocation] = useState('');
  const [jobType, setJobType] = useState('');
  const [revealedCount, setRevealedCount] = useState(0);

  const jobsData = typeof window !== 'undefined' && window.JobStackData ? window.JobStackData.JOBS : JOBS;
  const baseData = typeof window !== 'undefined' && window.JobStackData ? window.JobStackData.BASE_DATA : BASE_DATA;

  // Filter jobs based on current criteria
  const filteredJobs = useMemo(() => {
    const q = query.trim().toLowerCase();
    return jobsData.filter((j) => {
      const matchLoc = !location || j.loc === location;
      const matchType = !jobType || j.type === jobType;
      const matchText =
        !q ||
        j.title.toLowerCase().includes(q) ||
        j.company.toLowerCase().includes(q) ||
        j.skills.some((s) => s.toLowerCase().includes(q));
      return matchLoc && matchType && matchText;
    });
  }, [jobsData, query, location, jobType]);

  // Reset revealed cards count whenever search filter changes
  useEffect(() => {
    setRevealedCount(0);
  }, [query, location, jobType]);

  // Lock ref to guarantee strictly ONE card per scroll step
  const isStepLockedRef = useRef(false);

  // Step function to reveal exactly one additional card
  const stepNextCard = useCallback(() => {
    if (isStepLockedRef.current) return;
    if (filteredJobs.length === 0) return;

    // Cooldown lock ensures no two cards ever reveal simultaneously in the same step
    isStepLockedRef.current = true;
    setTimeout(() => {
      isStepLockedRef.current = false;
    }, 320);

    setRevealedCount((prev) => {
      if (prev >= filteredJobs.length) return prev;
      return prev + 1;
    });
  }, [filteredJobs.length]);

  // Handle wheel and keyboard scrolling strictly one card at a time
  useEffect(() => {
    const handleWheel = (e) => {
      // Downward wheel scroll reveals next card
      if (e.deltaY > 0) {
        stepNextCard();
      }
    };

    const handleKeyDown = (e) => {
      // DOWN arrow key or PageDown key
      if (e.key === 'ArrowDown' || e.key === 'PageDown') {
        // Prevent default only if not actively typing inside input
        if (document.activeElement?.tagName !== 'INPUT' && document.activeElement?.tagName !== 'SELECT') {
          e.preventDefault();
        }
        stepNextCard();
      }
    };

    const scrollContainer = document.getElementById('content') || window;
    scrollContainer.addEventListener('wheel', handleWheel, { passive: true });
    window.addEventListener('keydown', handleKeyDown);

    return () => {
      scrollContainer.removeEventListener('wheel', handleWheel);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [stepNextCard]);

  // Smooth scroll down to the newly revealed card
  useEffect(() => {
    if (revealedCount > 0) {
      const cards = document.querySelectorAll('.sequential-card');
      const latest = cards[cards.length - 1];
      if (latest) {
        latest.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
  }, [revealedCount]);

  const handleReset = () => {
    setQuery('');
    setLocation('');
    setJobType('');
    setRevealedCount(0);
  };

  const displayedJobs = useMemo(() => {
    return filteredJobs.slice(0, revealedCount);
  }, [filteredJobs, revealedCount]);

  return (
    <div className="explorer-view">
      {/* 1. Cinematic Centered Search Console Hero */}
      <section className="explorer-hero">
        <h2 className="explorer-hero-title">Job Explorer</h2>
        <p className="explorer-hero-sub">
          Targeted technology discovery across 300 Pakistan verified market positions
        </p>

        <div className="card explorer-search-console" role="search" aria-label="Job Explorer Search">
          {/* Main search bar */}
          <div className="search-input-wrap">
            <svg className="search-icon-svg" viewBox="0 0 24 24">
              <circle cx="11" cy="11" r="8" />
              <path d="m21 21-4.3-4.3" />
            </svg>
            <input
              id="q"
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search title, tech stack, or employer..."
              autoComplete="off"
              autoFocus
            />
            {query && (
              <button
                className="search-clear-btn"
                onClick={() => setQuery('')}
                aria-label="Clear query"
              >
                Clear
              </button>
            )}
          </div>

          {/* Location and Type Filters */}
          <div className="filters-row">
            <div className="field filter-select-wrap">
              <select
                id="loc"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
              >
                <option value="">All Locations ({baseData.jobs})</option>
                {baseData.locations.map(([city, count]) => (
                  <option key={city} value={city}>
                    {city} ({count})
                  </option>
                ))}
              </select>
            </div>

            <div className="chips chips-row" role="group" aria-label="Employment type">
              <button
                className="chip"
                aria-pressed={jobType === ''}
                onClick={() => setJobType('')}
              >
                All<em>{baseData.jobs}</em>
              </button>
              {baseData.types.map(([t, count]) => (
                <button
                  key={t}
                  className="chip"
                  aria-pressed={jobType === t}
                  onClick={() => setJobType(t)}
                >
                  {t}<em>{count}</em>
                </button>
              ))}
              {(query || location || jobType) && (
                <button className="chip reset" onClick={handleReset}>
                  Reset
                </button>
              )}
            </div>
          </div>

          {/* Status footer bar */}
          <div className="console-status-bar">
            <span>
              Matches:{' '}
              <span className="status-highlight">{filteredJobs.length}</span>{' '}
              positions · Revealed:{' '}
              <span className="status-highlight">{revealedCount}</span>
            </span>

            {revealedCount < filteredJobs.length && (
              <button
                className="scroll-hint-btn"
                onClick={stepNextCard}
                title="Click or scroll down to reveal next job card"
              >
                <span>Scroll or press ↓ to reveal next</span>
                <span>▼</span>
              </button>
            )}
          </div>
        </div>

        {/* Scroll indicator prompt */}
        {filteredJobs.length > 0 && revealedCount === 0 && (
          <div className="scroll-prompt-indicator" onClick={stepNextCard}>
            <span>Scroll down or press ↓ to reveal jobs</span>
            <svg viewBox="0 0 24 24">
              <path d="M6 9l6 6 6-6" />
            </svg>
          </div>
        )}
      </section>

      {/* 2. Sequential Job Card Stream (Strictly One Card at a Time) */}
      <section className="sequential-jobs-container" aria-label="Job Postings Feed">
        {displayedJobs.map((j, index) => (
          <button
            key={j.id}
            className="card job sequential-card"
            onClick={() => onSelectJob(j)}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '12px' }}>
              <div>
                <span className="card-step-badge">
                  POSITION #{index + 1} OF {filteredJobs.length} · ID #{('000' + j.id).slice(-3)}
                </span>
                <h3>{j.title}</h3>
                <p className="co" style={{ margin: '2px 0 10px 0' }}>
                  {j.company} · {j.loc}
                </p>
              </div>
              <span className="pill hot" style={{ margin: 0 }}>
                {j.type}
              </span>
            </div>

            <div>
              <span className="pill" style={{ opacity: 0.9 }}>
                {j.loc}
              </span>
              <span className="pill" style={{ opacity: 0.9 }}>
                {j.exp}
              </span>
            </div>

            <p className="skl" style={{ margin: '12px 0 8px 0' }}>
              {j.skills.join(' · ')}
            </p>

            <div className="foot">
              <span style={{ color: 'var(--red)', fontWeight: 700 }}>{j.salary}</span>
              <span>{j.posted}</span>
            </div>
          </button>
        ))}

        {filteredJobs.length === 0 && (
          <div className="card empty" style={{ maxWidth: '660px', margin: '0 auto', textAlign: 'center' }}>
            <h3>No jobs found</h3>
            <p className="sub">Try another search keyword, city, or reset your filters.</p>
          </div>
        )}

        {revealedCount > 0 && revealedCount >= filteredJobs.length && filteredJobs.length > 0 && (
          <div className="end-of-stream-card">
            <span>✓ All {filteredJobs.length} matching jobs revealed. Scroll up to review.</span>
          </div>
        )}
      </section>
    </div>
  );
}

if (typeof window !== 'undefined') {
  window.JobExplorer = JobExplorer;
}
