"""HealthTrack AI Backend Application Entry Point."""

from fastapi import FastAPI

app = FastAPI(
    title="HealthTrack AI API",
    description="Symptom analysis and health condition suggestion API",
    version="0.1.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint to verify backend service readiness."""
    return {"status": "ok"}
