import { useCallback, useEffect, useState } from "react";
import AnalysisForm from "./components/AnalysisForm";
import ExplanationDashboard from "./components/ExplanationDashboard";
import HealthBadge from "./components/HealthBadge";
import { analyzeContent, fetchHealth } from "./services/api";
import "./App.css";

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthStatus, setHealthStatus] = useState("checking");
  const [healthError, setHealthError] = useState("");

  const [claimText, setClaimText] = useState("");
  const [imageFile, setImageFile] = useState(null);

  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const checkBackendHealth = useCallback(async () => {
    setHealthStatus("checking");
    setHealthError("");
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthStatus("online");
    } catch (err) {
      setHealth(null);
      setHealthStatus("offline");
      setHealthError(err.message || "Unable to reach backend");
    }
  }, []);

  useEffect(() => {
    checkBackendHealth();
  }, [checkBackendHealth]);

  async function handleSubmit(event) {
    event.preventDefault();
    setErrorMessage("");

    if (!claimText.trim() && !imageFile) {
      setErrorMessage("Please enter claim text or select an image before analyzing.");
      return;
    }

    setIsSubmitting(true);
    try {
      const data = await analyzeContent({ claimText, imageFile });
      setResult(data);
      if (healthStatus === "offline") {
        checkBackendHealth();
      }
    } catch (err) {
      setErrorMessage(err.message || "Unexpected error while analyzing content.");
    } finally {
      setIsSubmitting(false);
    }
  }

  function handleClear() {
    setClaimText("");
    setImageFile(null);
    setResult(null);
    setErrorMessage("");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Multimodal Explainable AI</p>
          <h1>Digital Misinformation Inspector</h1>
        </div>
        <HealthBadge
          health={health}
          status={healthStatus}
          error={healthError}
          onRefresh={checkBackendHealth}
        />
      </header>

      {errorMessage && (
        <div className="alert alert--error" role="alert">
          <strong>Error:</strong> {errorMessage}
        </div>
      )}

      <main className="workspace-grid">
        <AnalysisForm
          claimText={claimText}
          setClaimText={setClaimText}
          imageFile={imageFile}
          setImageFile={setImageFile}
          onSubmit={handleSubmit}
          onClear={handleClear}
          isSubmitting={isSubmitting}
        />

        {isSubmitting && (
          <div className="card loading-banner">
            <div className="spinner" />
            <div>
              <strong>Running multimodal pipeline...</strong>
              <p className="muted">
                Executing EasyOCR, BERT classification, OpenCLIP alignment, and fusion.
                First run may take extra time while weights load into memory.
              </p>
            </div>
          </div>
        )}

        <ExplanationDashboard result={result} />
      </main>
    </div>
  );
}