/**
 * HealthTrack AI API Client.
 *
 * Communicates with backend /api/predict endpoint with comprehensive
 * error mapping and network failure handling.
 */

export const UNABLE_TO_PREDICT_ERROR = 'Unable to predict conditions at this time';
export const ENTER_AT_LEAST_ONE_ERROR = 'Please enter at least one symptom';

/**
 * Predict potential conditions from user symptoms input.
 *
 * @param {string} symptomsText - User-entered symptom string.
 * @returns {Promise<{predictions: Array<{condition: string, confidence: number}>, recognized_symptoms: string[], unrecognized_symptoms: string[]}>}
 */
export async function predictConditions(symptomsText) {
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ symptoms: symptomsText }),
    });

    const data = await response.json();

    if (!response.ok) {
      // Use server provided exact error message if present, else fallback
      const errorMsg = data && data.error ? data.error : UNABLE_TO_PREDICT_ERROR;
      throw new Error(errorMsg);
    }

    return data;
  } catch (err) {
    // If it's a known validation message, pass it through
    if (err.message === ENTER_AT_LEAST_ONE_ERROR || err.message === UNABLE_TO_PREDICT_ERROR || err.message.includes('500 characters')) {
      throw err;
    }
    // Network failures, connection refused, or unexpected JSON parse errors
    throw new Error(UNABLE_TO_PREDICT_ERROR);
  }
}
