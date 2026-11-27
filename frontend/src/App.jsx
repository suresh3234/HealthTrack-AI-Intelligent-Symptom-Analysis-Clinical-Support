import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import SymptomInputForm from './components/SymptomInputForm';
import ResultsPage from './pages/ResultsPage';
import './App.css';

export default function App() {
  return (
    <BrowserRouter>
      <header className="app-header">
        <div className="header-inner">
          <div className="logo-title">
            <span className="logo-icon">+</span>
            <h1>HealthTrack AI</h1>
          </div>
          <span className="app-tagline">Clinical Symptom Analyzer</span>
        </div>
      </header>

      <main className="main-content">
        <Routes>
          <Route path="/" element={<SymptomInputForm />} />
          <Route path="/results" element={<ResultsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>

      <footer className="app-footer">
        <p>HealthTrack AI &bull; Educational Decision Support &bull; Not a Medical Diagnosis</p>
      </footer>
    </BrowserRouter>
  );
}
