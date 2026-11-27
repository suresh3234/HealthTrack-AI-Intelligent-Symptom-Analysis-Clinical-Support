import React, { useEffect } from 'react';
import { useLocation, useNavigate, Link } from 'react-router-dom';

export default function ResultsPage() {
  const location = useLocation();
  const navigate = useNavigate();
  const data = location.state;

  // R3/R4 Guard: If opened directly with no state data, redirect immediately to '/'
  useEffect(() => {
    if (!data || !data.predictions || data.predictions.length === 0) {
      navigate('/', { replace: true });
    }
  }, [data, navigate]);

  if (!data || !data.predictions || data.predictions.length === 0) {
    return (
      <div className="card">
        <p>No prediction data available. Redirecting to symptom entry...</p>
      </div>
    );
  }

  const { userInput, predictions, recognizedSymptoms, unrecognizedSymptoms } = data;

  const handleSaveResults = () => {
    const payload = {
      timestamp: new Date().toISOString(),
      symptoms_input: userInput,
      recognized_symptoms: recognizedSymptoms,
      unrecognized_symptoms: unrecognizedSymptoms,
      predictions: predictions.map((p) => ({
        condition: p.condition,
        confidence_score: p.confidence,
        confidence_percentage: `${(p.confidence * 100).toFixed(1)}%`,
      })),
      disclaimer:
        'HealthTrack AI provides educational suggestions only based on synthetic data modeling. This is not medical advice or a clinical diagnosis. Always consult a licensed healthcare professional.',
    };

    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `healthtrack-predictions-${Date.now()}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="card results-container">
      <div className="brand-header">
        <span className="badge">Results</span>
        <h2>Differential Suggestions</h2>
        <p className="subtitle">
          Based on the symptoms you reported, our machine learning model identified the following potential conditions.
        </p>
      </div>

      <div className="symptoms-summary">
        {recognizedSymptoms && recognizedSymptoms.length > 0 && (
          <div className="tag-group">
            <span className="tag-label">Recognized Symptoms:</span>
            <div className="tags">
              {recognizedSymptoms.map((symptom) => (
                <span key={symptom} className="tag tag-success">
                  {symptom}
                </span>
              ))}
            </div>
          </div>
        )}

        {unrecognizedSymptoms && unrecognizedSymptoms.length > 0 && (
          <div className="tag-group">
            <span className="tag-label">Ignored / Unrecognized:</span>
            <div className="tags">
              {unrecognizedSymptoms.map((symptom) => (
                <span key={symptom} className="tag tag-warning">
                  {symptom}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="predictions-list">
        <h3>Top Predicted Conditions ({predictions.length})</h3>
        {predictions.map((item, index) => {
          const percentage = Math.round(item.confidence * 100);
          return (
            <div key={item.condition} className="prediction-item">
              <div className="prediction-header">
                <span className="condition-rank">#{index + 1}</span>
                <span className="condition-name">{item.condition}</span>
                <span className="confidence-value">{percentage}%</span>
              </div>
              <div className="progress-bar-container">
                <div
                  className="progress-bar-fill"
                  style={{ width: `${Math.max(percentage, 3)}%` }}
                  aria-valuenow={percentage}
                  aria-valuemin="0"
                  aria-valuemax="100"
                />
              </div>
              <span className="confidence-label">
                Model Confidence: {item.confidence.toFixed(4)}
              </span>
            </div>
          );
        })}
      </div>

      <div className="disclaimer-banner">
        <strong>Medical Notice:</strong> Confidence scores reflect statistical correlation within our synthetic training dataset, not clinical probability. This is not a medical diagnosis. Please consult a qualified doctor for diagnosis and treatment.
      </div>

      <div className="action-row">
        <button
          type="button"
          className="btn-primary"
          onClick={handleSaveResults}
        >
          Save results
        </button>
        <Link to="/" className="btn-secondary">
          Check other symptoms
        </Link>
      </div>
    </div>
  );
}
