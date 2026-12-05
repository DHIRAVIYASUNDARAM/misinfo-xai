export default function HealthBadge({ health, status, error, onRefresh }) {
  const isOnline = status === "online" && health?.status === "ok";
  const isChecking = status === "checking";

  const badgeClass = isOnline
    ? "health-pill health-pill--ok"
    : isChecking
      ? "health-pill health-pill--checking"
      : "health-pill health-pill--offline";

  const statusText = isOnline
    ? `Backend Online · ${health.device?.toUpperCase() || "CPU"}`
    : isChecking
      ? "Checking Backend..."
      : "Backend Offline";

  return (
    <div className="health-bar">
      <div className={badgeClass} title={error || ""}>
        <span className="status-dot" />
        <span>{statusText}</span>
      </div>

      {isOnline && health.models && (
        <span className="health-meta">
          BERT: <code>{health.models.text_model_name}</code> · CLIP:{" "}
          <code>{health.models.clip_model_name}</code>
        </span>
      )}

      {!isOnline && error && <span className="health-error-note">{error}</span>}

      <button
        type="button"
        className="btn btn--ghost btn--sm"
        onClick={onRefresh}
        disabled={isChecking}
      >
        Refresh
      </button>
    </div>
  );
}