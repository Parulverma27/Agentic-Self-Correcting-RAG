import React, { useState, useEffect } from 'react';
import {
  Sparkles,
  Box,
  Target,
  Check,
  X,
  Sliders,
  ArrowRight
} from 'lucide-react';
import { gradingStrategies } from '../data/mockData';
import { fetchGraders } from '../services/api';

const PLAYGROUND_SUPPORTED = new Set(['cross_encoder', 'llm', 'similarity_threshold']);

export default function StrategiesView({ onTryStrategy, onNavigate }) {
  const [strategies, setStrategies] = useState(gradingStrategies);

  useEffect(() => {
    fetchGraders().then((res) => {
      if (res && Array.isArray(res.strategies)) {
        const byId = Object.fromEntries(res.strategies.map((s) => [s.id, s]));
        setStrategies((prev) =>
          prev.map((item) => {
            const live = byId[item.id];
            if (!live) return item;
            return {
              ...item,
              threshold: typeof live.threshold === 'number' ? live.threshold : item.threshold,
              model: live.model || item.model,
              latencyDesc: live.latency_profile || item.latencyDesc
            };
          })
        );
      }
    });
  }, []);

  const getStrategyIcon = (id) => {
    if (id === 'llm') return Sparkles;
    if (id === 'cross_encoder' || id === 'crag_nli') return Box;
    if (id === 'hybrid_cascade') return Sliders;
    return Target;
  };

  return (
    <div className="strategies-view">
      {/* Header */}
      <div className="section-header">
        <h2 className="section-title">Relevance-Grading Strategies &amp; Baselines (6)</h2>
        <p className="section-subtitle">
          Every grader plugs into the exact same retrieval and generation pipeline — compare speed, LLM cost, and audited verdicts below.
        </p>
      </div>

      {/* Strategy Cards Grid */}
      <div className="strategies-grid-3">
        {strategies.map((strat) => {
          const Icon = getStrategyIcon(strat.id);
          const inPlayground = PLAYGROUND_SUPPORTED.has(strat.id);

          return (
            <div key={strat.id} className={`strategy-card ${strat.theme}`} id={`strategy-card-${strat.id}`}>
              <div>
                {/* Badge Icon */}
                <div
                  className="strategy-badge-icon"
                  style={{
                    backgroundColor: strat.badgeBg,
                    border: `1px solid ${strat.badgeBorder}`,
                    color: strat.badgeColor
                  }}
                >
                  <Icon size={22} strokeWidth={2.2} />
                </div>

                {/* Subtitle & Title */}
                <div className="strategy-subtitle" style={{ color: strat.badgeColor }}>
                  {strat.code}
                </div>
                <h3 className="strategy-name">{strat.name}</h3>

                {/* Features List */}
                <ul className="strategy-feature-list">
                  {strat.features.map((feature, idx) => (
                    <li key={idx} className="strategy-feature-item">
                      {feature.positive ? (
                        <div
                          style={{
                            color: '#10b981',
                            marginTop: '2px',
                            display: 'flex',
                            alignItems: 'center'
                          }}
                        >
                          <Check size={16} strokeWidth={2.5} />
                        </div>
                      ) : (
                        <div
                          style={{
                            color: '#ef4444',
                            marginTop: '2px',
                            display: 'flex',
                            alignItems: 'center'
                          }}
                        >
                          <X size={16} strokeWidth={2.5} />
                        </div>
                      )}
                      <span>{feature.text}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Model, Threshold & Action Button */}
              <div>
                <div
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '6px',
                    fontSize: '12px',
                    color: '#64748b',
                    padding: '10px 12px',
                    background: '#f8fafc',
                    borderRadius: '8px',
                    marginBottom: '14px',
                    border: '1px solid #e2e8f0'
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                    <span>Decision Threshold</span>
                    <strong className="mono-num" style={{ color: '#0f172a' }}>
                      {strat.threshold > 0 ? strat.threshold.toFixed(2) : 'None'}
                    </strong>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px' }}>
                    <span>Profile</span>
                    <span style={{ color: '#334155', fontWeight: 600, textAlign: 'right' }}>
                      {strat.latencyDesc}
                    </span>
                  </div>
                </div>

                <button
                  id={`btn-action-${strat.id}`}
                  className="strategy-btn"
                  style={{
                    backgroundColor: strat.btnColor,
                    color: '#ffffff',
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '6px'
                  }}
                  onClick={() => {
                    if (inPlayground && onTryStrategy) {
                      onTryStrategy(strat.id);
                    } else if (onNavigate) {
                      onNavigate('benchmarks');
                    }
                  }}
                >
                  {inPlayground ? 'Try in Playground' : 'View Benchmark Data'}
                  <ArrowRight size={15} />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
