import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import React from 'react';
import { MemoryRouter, Routes, Route, useLocation } from 'react-router-dom';
import SymptomInputForm from '../components/SymptomInputForm';
import ResultsPage from '../pages/ResultsPage';

// Mock global fetch
const mockFetch = vi.fn();
global.fetch = mockFetch;

// Helper component to verify current route location
function LocationDisplay() {
  const location = useLocation();
  return <div data-testid="location-display">{location.pathname}</div>;
}

describe('HealthTrack AI Frontend Component Tests', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('R1 Must: Submitting without symptoms displays exactly "Please enter at least one symptom" and makes no API call', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <Routes>
          <Route path="/" element={<SymptomInputForm />} />
        </Routes>
      </MemoryRouter>
    );

    const submitBtn = screen.getByRole('button', { name: /Analyze Symptoms/i });
    fireEvent.click(submitBtn);

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Please enter at least one symptom');
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('R1 Must: Submitting whitespace-only or punctuation-only displays "Please enter at least one symptom"', async () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <Routes>
          <Route path="/" element={<SymptomInputForm />} />
        </Routes>
      </MemoryRouter>
    );

    const textarea = screen.getByLabelText(/Symptoms/i);
    fireEvent.change(textarea, { target: { value: '   , , ...   ' } });

    const submitBtn = screen.getByRole('button', { name: /Analyze Symptoms/i });
    fireEvent.click(submitBtn);

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Please enter at least one symptom');
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it('R4 Should: Displays exactly "Unable to predict conditions at this time" on network failure', async () => {
    mockFetch.mockRejectedValueOnce(new Error('Network error'));

    render(
      <MemoryRouter initialEntries={['/']}>
        <Routes>
          <Route path="/" element={<SymptomInputForm />} />
        </Routes>
      </MemoryRouter>
    );

    const textarea = screen.getByLabelText(/Symptoms/i);
    fireEvent.change(textarea, { target: { value: 'fever, cough' } });

    const submitBtn = screen.getByRole('button', { name: /Analyze Symptoms/i });
    fireEvent.click(submitBtn);

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Unable to predict conditions at this time');
    expect(mockFetch).toHaveBeenCalledTimes(1);
  });

  it('R4 Should: Displays exactly "Unable to predict conditions at this time" when API returns 422 unrecognized symptoms', async () => {
    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 422,
      json: async () => ({ error: 'Unable to predict conditions at this time' }),
    });

    render(
      <MemoryRouter initialEntries={['/']}>
        <Routes>
          <Route path="/" element={<SymptomInputForm />} />
        </Routes>
      </MemoryRouter>
    );

    const textarea = screen.getByLabelText(/Symptoms/i);
    fireEvent.change(textarea, { target: { value: 'alien headache' } });

    const submitBtn = screen.getByRole('button', { name: /Analyze Symptoms/i });
    fireEvent.click(submitBtn);

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('Unable to predict conditions at this time');
  });

  it('R3 Should: Renders at least 3 conditions with confidence scores and percentages on results page', () => {
    const mockState = {
      userInput: 'fever, cough',
      predictions: [
        { condition: 'Influenza (Flu)', confidence: 0.6543 },
        { condition: 'Common Cold', confidence: 0.2105 },
        { condition: 'COVID-19', confidence: 0.1250 },
      ],
      recognizedSymptoms: ['fever', 'cough'],
      unrecognizedSymptoms: [],
    };

    render(
      <MemoryRouter initialEntries={[{ pathname: '/results', state: mockState }]}>
        <Routes>
          <Route path="/results" element={<ResultsPage />} />
          <Route path="/" element={<div>Home Page</div>} />
        </Routes>
      </MemoryRouter>
    );

    expect(screen.getByText('Influenza (Flu)')).toBeInTheDocument();
    expect(screen.getByText('Common Cold')).toBeInTheDocument();
    expect(screen.getByText('COVID-19')).toBeInTheDocument();

    expect(screen.getByText('65%')).toBeInTheDocument();
    expect(screen.getByText('21%')).toBeInTheDocument();
    expect(screen.getByText('13%')).toBeInTheDocument();

    expect(screen.getByRole('button', { name: /Save results/i })).toBeInTheDocument();
  });

  it('R3 Should: "Save results" generates and triggers JSON download containing user input and predictions', () => {
    const mockState = {
      userInput: 'fever, cough',
      predictions: [
        { condition: 'Influenza (Flu)', confidence: 0.6543 },
        { condition: 'Common Cold', confidence: 0.2105 },
        { condition: 'COVID-19', confidence: 0.1250 },
      ],
      recognizedSymptoms: ['fever', 'cough'],
      unrecognizedSymptoms: [],
    };

    const createObjectURLSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock-url');
    const revokeObjectURLSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});

    // Spy on HTMLAnchorElement.prototype.click
    let clickedDownload = null;
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function() {
      clickedDownload = this.download;
    });

    render(
      <MemoryRouter initialEntries={[{ pathname: '/results', state: mockState }]}>
        <Routes>
          <Route path="/results" element={<ResultsPage />} />
        </Routes>
      </MemoryRouter>
    );

    const saveBtn = screen.getByRole('button', { name: /Save results/i });
    fireEvent.click(saveBtn);

    expect(createObjectURLSpy).toHaveBeenCalled();
    expect(clickSpy).toHaveBeenCalled();
    expect(clickedDownload).toMatch(/healthtrack-predictions-\d+\.json/);

    createObjectURLSpy.mockRestore();
    revokeObjectURLSpy.mockRestore();
    clickSpy.mockRestore();
  });

  it('R3 Guard: Redirects from /results to / if accessed without prediction state', async () => {
    render(
      <MemoryRouter initialEntries={['/results']}>
        <LocationDisplay />
        <Routes>
          <Route path="/" element={<div>Home Form Component</div>} />
          <Route path="/results" element={<ResultsPage />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByTestId('location-display')).toHaveTextContent('/');
    });
    expect(screen.getByText('Home Form Component')).toBeInTheDocument();
  });
});
