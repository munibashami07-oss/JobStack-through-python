import React, { useState, useEffect, useRef } from 'react';
import { BASE_DATA } from './jobstackData.js';

/* ---- Scroll-triggered reveal hook ----
   Overview statistic cards and sections appear ONLY when the user scrolls down and reaches them.
   They do NOT appear automatically on page load.
*/
function useScrollReveal() {
  const containerRef = useRef(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // Check for reduced motion preference
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReducedMotion) {
      container.querySelectorAll('.reveal-card, .reveal-section, .reveal').forEach(el => {
        el.classList.add('visible');
      });
      return;
    }

    const scrollContainer = container.closest('.content') || document.getElementById('content') || window;
    let kpisTriggered = false;

    // Observe remaining sections so they appear sequentially as user scrolls down
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting && kpisTriggered) {
            entry.target.classList.add('visible');
            observer.unobserve(entry.target);
          }
        });
      },
      {
        root: scrollContainer instanceof HTMLElement ? scrollContainer : null,
        threshold: 0.08,
        rootMargin: '0px 0px -25px 0px',
      }
    );

    const sectionElements = container.querySelectorAll('.reveal-section');
    sectionElements.forEach(el => observer.observe(el));

    const triggerCardsSequence = () => {
      if (kpisTriggered) return;
      kpisTriggered = true;

      // 1. Reveal four statistic cards one after another with staggered delay
      const cards = container.querySelectorAll('.reveal-card');
      cards.forEach((card, i) => {
        setTimeout(() => {
          card.classList.add('visible');
        }, i * 130);
      });

      // 2. Reveal any sections currently in viewport
      sectionElements.forEach((sec) => {
        const rect = sec.getBoundingClientRect();
        const rootBottom = scrollContainer instanceof HTMLElement
          ? scrollContainer.getBoundingClientRect().bottom
          : window.innerHeight;
        if (rect.top < rootBottom - 20) {
          setTimeout(() => {
            sec.classList.add('visible');
            observer.unobserve(sec);
          }, 350);
        }
      });
    };

    const handleScroll = () => {
      const st = scrollContainer instanceof HTMLElement
        ? scrollContainer.scrollTop
        : (window.pageYOffset || document.documentElement.scrollTop);
      // Trigger only when user scrolls down
      if (st > 10 && !kpisTriggered) {
        triggerCardsSequence();
      }
    };

    const handleWheel = (e) => {
      // Trigger when user scrolls downward with mouse wheel
      if (e.deltaY > 0 && !kpisTriggered) {
        triggerCardsSequence();
      }
    };

    scrollContainer.addEventListener('scroll', handleScroll, { passive: true });
    scrollContainer.addEventListener('wheel', handleWheel, { passive: true });

    return () => {
      scrollContainer.removeEventListener('scroll', handleScroll);
      scrollContainer.removeEventListener('wheel', handleWheel);
      observer.disconnect();
    };
  }, []);

  return containerRef;
}

export default function Dashboard() {
  const [activeSlice, setActiveSlice] = useState(null);
  const revealRef = useScrollReveal();

  const D = typeof window !== 'undefined' && window.JobStackData ? window.JobStackData.BASE_DATA : BASE_DATA;

  // Pie chart calculation
  const totalLoc = D.locations.reduce((acc, r) => acc + r[1], 0);
  const c = 90;
  const r = 86;
  let angle = -Math.PI / 2;

  const slices = D.locations.map((it, i) => {
    const nextAngle = angle + (it[1] / totalLoc) * Math.PI * 2;
    const x1 = c + r * Math.cos(angle);
    const y1 = c + r * Math.sin(angle);
    const x2 = c + r * Math.cos(nextAngle);
    const y2 = c + r * Math.sin(nextAngle);
    const midAngle = (angle + nextAngle) / 2;
    const dx = (Math.cos(midAngle) * 9).toFixed(1);
    const dy = (Math.sin(midAngle) * 9).toFixed(1);
    const largeArcFlag = nextAngle - angle > Math.PI ? 1 : 0;
    const pathD = `M${c} ${c}L${x1} ${y1}A${r} ${r} 0 ${largeArcFlag} 1 ${x2} ${y2}Z`;

    const sliceColor =
      i === 0 ? '#ff2d2d' : `hsl(0,0%,${7 + (i - 1) * 6}%)`;

    angle = nextAngle;

    return {
      index: i,
      label: it[0],
      count: it[1],
      pct: Math.round((it[1] / D.jobs) * 100),
      color: sliceColor,
      d: pathD,
      dx,
      dy,
    };
  });

  // Weekly Line Chart points
  const linePoints = D.weekly.map((n, i) => [
    14 + i * (292 / (D.weekly.length - 1)),
    120 - (n / 35) * 100,
  ]);
  const polylineStr = linePoints
    .map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`)
    .join(' ');

  return (
    <div className="dashboard-view" ref={revealRef}>
      <h2 className="page-title">Overview</h2>

      {/* 4 Statistic Cards: Reveal individually only upon scroll */}
      <div className="kpis">
        <div className="card kpi reveal-card" style={{ transitionDelay: '0ms' }}>
          <b>{D.jobs}</b>
          <span>Total jobs in the dataset</span>
        </div>
        <div className="card kpi reveal-card" style={{ transitionDelay: '130ms' }}>
          <b>{D.companies}</b>
          <span>Companies</span>
        </div>
        <div className="card kpi reveal-card" style={{ transitionDelay: '260ms' }}>
          <b>{D.locations.length}</b>
          <span>Locations</span>
        </div>
        <div className="card kpi reveal-card" style={{ transitionDelay: '390ms' }}>
          <b>{D.skills}</b>
          <span>Extracted skills</span>
        </div>
      </div>

      <div className="grid">
        {/* Jobs by location (Pie Chart) */}
        <div className="card reveal-section">
          <h3>Jobs by location</h3>
          <p className="sub">Bigger slices are where most companies are hiring.</p>
          <div className="pie">
            <div className="pw">
              <svg viewBox="0 0 180 180" role="img" aria-label="Jobs by location">
                {slices.map((sl) => {
                  const isHovered = activeSlice === sl.index;
                  return (
                    <path
                      key={sl.index}
                      className={`slice ${isHovered ? 'on' : ''}`}
                      d={sl.d}
                      fill={sl.color}
                      stroke={isHovered ? '#ffffff' : '#1a1a1e'}
                      strokeWidth={isHovered ? '2.5' : '1.5'}
                      style={{
                        transform: isHovered
                          ? `translate(${sl.dx * 1.3}px, ${sl.dy * 1.3}px) scale(1.05)`
                          : 'none',
                        opacity:
                          activeSlice !== null && activeSlice !== sl.index
                            ? 0.35
                            : 1,
                        filter: isHovered ? 'drop-shadow(0 0 10px rgba(255, 45, 45, 0.75))' : 'none',
                        transition: 'transform .22s cubic-bezier(0.16, 1, 0.3, 1), opacity .2s ease, filter .2s ease',
                        cursor: 'crosshair',
                      }}
                      onMouseEnter={() => setActiveSlice(sl.index)}
                      onMouseLeave={() => setActiveSlice(null)}
                    >
                      <title>{`${sl.label}: ${sl.count} jobs (${sl.pct}%)`}</title>
                    </path>
                  );
                })}
              </svg>
              <div
                className={`pie-tip ${activeSlice !== null ? 'show' : ''}`}
                aria-live="polite"
              >
                {activeSlice !== null && (
                  <div>
                    <span className="pie-tip-title">{slices[activeSlice].label}</span>
                    <span className="pie-tip-val">{slices[activeSlice].count} jobs</span>
                    <span className="pie-tip-pct">({slices[activeSlice].pct}%)</span>
                  </div>
                )}
              </div>
            </div>

            <ul className="legend">
              {slices.map((sl) => {
                const isActive = activeSlice === sl.index;
                return (
                  <li
                    key={sl.index}
                    className={isActive ? 'active' : ''}
                    onMouseEnter={() => setActiveSlice(sl.index)}
                    onMouseLeave={() => setActiveSlice(null)}
                  >
                    <span className="sw" style={{ background: sl.color }}></span>
                    {sl.label}
                    <em>{sl.count}</em>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>

        {/* Top skills (Bar Chart) */}
        <div className="card reveal-section">
          <h3>Top skills</h3>
          <p className="sub">
            Jobs mentioning each skill, out of {D.skills} extracted skills.
          </p>
          {D.skillsTop.map(([name, count]) => (
            <div
              key={name}
              className="row"
              title={`${name}: ${count} jobs (${Math.round((count / 300) * 100)}% market share)`}
            >
              <span>{name}</span>
              <div className="track">
                <div
                  className="fill"
                  style={{ width: `${(count / 150) * 100}%` }}
                ></div>
              </div>
              <i>{count}</i>
            </div>
          ))}
        </div>

        {/* Top hiring companies (Bar Chart) */}
        <div className="card reveal-section">
          <h3>Top hiring companies</h3>
          <p className="sub">
            Open jobs per company, from {D.companies} companies.
          </p>
          {D.companyTop.map(([comp, count]) => (
            <div
              key={comp}
              className="row"
              title={`${comp}: ${count} open positions`}
            >
              <span>{comp}</span>
              <div className="track">
                <div
                  className="fill"
                  style={{ width: `${(count / 24) * 100}%` }}
                ></div>
              </div>
              <i>{count}</i>
            </div>
          ))}
        </div>

        {/* Jobs posted per week (Line Chart) */}
        <div className="card line reveal-section">
          <h3>Jobs posted per week</h3>
          <p className="sub">300 jobs over 12 weeks.</p>
          <svg viewBox="0 0 320 150" role="img" aria-label="Jobs posted per week">
            <line x1="14" y1="120" x2="306" y2="120" stroke="currentColor" opacity=".3" />
            <polyline
              points={polylineStr}
              fill="none"
              stroke="var(--bone)"
              strokeWidth="2.5"
              strokeLinejoin="miter"
            />
            {linePoints.map(([x, y], idx) => (
              <g key={idx} className="pt">
                <circle cx={x.toFixed(1)} cy={y.toFixed(1)} r="14" fill="transparent" />
                {/* Guide line down to axis on hover */}
                <line
                  className="pt-guide"
                  x1={x.toFixed(1)}
                  y1={y.toFixed(1)}
                  x2={x.toFixed(1)}
                  y2="120"
                  stroke="#ff2d2d"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                  opacity="0"
                />
                <circle
                  className="dt"
                  cx={x.toFixed(1)}
                  cy={y.toFixed(1)}
                  r="4"
                  fill="#ff2d2d"
                />
                {/* Tooltip badge on hover */}
                <g className="tip-badge">
                  <rect
                    x={(x - 26).toFixed(1)}
                    y={(y - 24).toFixed(1)}
                    width="52"
                    height="18"
                    rx="2"
                    fill="#111113"
                    stroke="#ff2d2d"
                    strokeWidth="1"
                  />
                  <text
                    x={x.toFixed(1)}
                    y={(y - 12).toFixed(1)}
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fontFamily="JetBrains Mono, monospace"
                    fill="#ffffff"
                  >
                    {D.weekly[idx]} jobs
                  </text>
                </g>
              </g>
            ))}
            <text
              x="14"
              y="140"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
              fill="currentColor"
            >
              Week 1
            </text>
            <text
              x="306"
              y="140"
              fontSize="10"
              textAnchor="end"
              fontFamily="JetBrains Mono, monospace"
              fill="currentColor"
            >
              Week 12
            </text>
          </svg>
        </div>

        {/* Jobs by type (Bar Chart) */}
        <div className="card reveal-section">
          <h3>Jobs by type</h3>
          <p className="sub">Share of the 300 jobs.</p>
          {D.types.map(([type, count]) => (
            <div
              key={type}
              className="row"
              title={`${type}: ${count} jobs (${Math.round((count / 300) * 100)}%)`}
            >
              <span>{type}</span>
              <div className="track">
                <div
                  className="fill"
                  style={{ width: `${(count / 200) * 100}%` }}
                ></div>
              </div>
              <i>{count}</i>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

if (typeof window !== 'undefined') {
  window.Dashboard = Dashboard;
}
