import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { predictConditions, ENTER_AT_LEAST_ONE_ERROR } from '../api';

const MAX_CHARS = 500;

export default function SymptomInputForm() {
  const [symptoms, setSymptoms] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    // Client-side validation: ensure non-empty and contains alphanumeric characters
    const trimmed = symptoms.trim();
    const hasAlphanumeric = /[a-zA-Z0-9]/.test(trimmed);

    if (!trimmed || !hasAlphanumeric) {
      setError(ENTER_AT_LEAST_ONE_ERROR);
      return;
    }

    if (trimmed.length > MAX_CHARS) {
      setError(`Input exceeds maximum limit of ${MAX_CHARS} characters`);
      return;
    }

    setLoading(true);
    try {
      const result = await predictConditions(trimmed);
      // Navigate to results page with prediction payload and original input in state
      navigate('/results', {
        state: {
          userInput: trimmed,
          predictions: result.predictions,
          recognizedSymptoms: result.recognized_symptoms,
          unrecognizedSymptoms: result.unrecognized_symptoms,
        },
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card form-container">
      <div className="brand-header">
        <span className="badge">HealthTrack AI</span>
        <h2>Check Your Symptoms</h2>
        <p className="subtitle">
          Enter your current symptoms below to receive differential suggestions before your healthcare visit.
        </p>
      </div>

      <form onSubmit={handleSubmit} noValidate>
        <div className="form-group">
          <label htmlFor="symptoms-input">
            Symptoms (separated by commas or newlines)
          </label>
          <textarea
            id="symptoms-input"
            rows="5"
            maxLength={MAX_CHARS}
            placeholder="e.g., fever, dry cough, sore throat, fatigue"
            value={symptoms}
            onChange={(e) => setSymptoms(e.target.value)}
            disabled={loading}
          />
          <div className="char-counter">
            {symptoms.length} / {MAX_CHARS} characters
          </div>
        </div>

        {error && (
          <div className="error-alert" role="alert">
            {error}
          </div>
        )}

        <button
          type="submit"
          className="btn-primary"
          disabled={loading}
        >
          {loading ? 'Analyzing Symptoms...' : 'Analyze Symptoms'}
        </button>
      </form>

      <div className="info-box">
        <p><strong>Supported Examples:</strong> fever, cough, fatigue, shortness of breath, headache, sore throat, runny nose, sneezing, chest pain, wheezing, nausea, vomiting, diarrhea, abdominal pain, loss of appetite, joint pain, muscle aches, chills, sweating, dizziness, itching, skin rash, loss of smell, nasal congestion, earache.</p>
      </div>
    </div>
  );
}
