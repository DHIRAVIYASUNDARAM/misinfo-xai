import { useEffect, useRef, useState } from "react";

const SAMPLE_CLAIMS = [
  {
    label: "Sensational Health Claim",
    text: "Breaking news: drinking hot lemon water overnight completely cures viral infections.",
  },
  {
    label: "Factual Weather / Scene",
    text: "A solid dark blue background image with no embedded text.",
  },
  {
    label: "Viral Rumor Check",
    text: "Urgent forward: government announces free cash transfer to all citizens starting tomorrow.",
  },
];

export default function AnalysisForm({
  claimText,
  setClaimText,
  imageFile,
  setImageFile,
  onSubmit,
  onClear,
  isSubmitting,
}) {
  const fileInputRef = useRef(null);
  const [previewUrl, setPreviewUrl] = useState(null);

  useEffect(() => {
    if (!imageFile) {
      setPreviewUrl(null);
      return;
    }
    const objectUrl = URL.createObjectURL(imageFile);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [imageFile]);

  function handleFileChange(event) {
    const selected = event.target.files?.[0] || null;
    setImageFile(selected);
  }

  function handleClearAll() {
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
    onClear();
  }

  const canSubmit = !isSubmitting && (Boolean(claimText.trim()) || Boolean(imageFile));

  return (
    <form className="card form-card" onSubmit={onSubmit}>
      <div className="card__header">
        <h2>Inspect Content</h2>
        <span className="muted">Text-only, image-only, or multimodal</span>
      </div>

      <div className="presets">
        <span className="presets__label">Sample claims:</span>
        {SAMPLE_CLAIMS.map((sample) => (
          <button
            key={sample.label}
            type="button"
            className="chip"
            onClick={() => setClaimText(sample.text)}
            disabled={isSubmitting}
          >
            {sample.label}
          </button>
        ))}
      </div>

      <div className="field">
        <label htmlFor="claim-text">Claim or Caption Text</label>
        <textarea
          id="claim-text"
          rows={4}
          placeholder="Paste a headline, social media claim, or caption to verify..."
          value={claimText}
          onChange={(e) => setClaimText(e.target.value)}
          disabled={isSubmitting}
        />
      </div>

      <div className="field">
        <label htmlFor="image-upload">Optional Image (Screenshot, Meme, Photo)</label>
        <input
          ref={fileInputRef}
          id="image-upload"
          type="file"
          accept="image/png,image/jpeg,image/webp,image/bmp,image/gif"
          onChange={handleFileChange}
          disabled={isSubmitting}
        />
      </div>

      {previewUrl && (
        <div className="preview-box">
          <img src={previewUrl} alt="Selected upload preview" className="preview-box__img" />
          <div className="preview-box__meta">
            <p className="preview-box__name">{imageFile?.name}</p>
            <p className="muted">
              {((imageFile?.size || 0) / 1024).toFixed(1)} KB
            </p>
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={() => {
                if (fileInputRef.current) fileInputRef.current.value = "";
                setImageFile(null);
              }}
              disabled={isSubmitting}
            >
              Remove Image
            </button>
          </div>
        </div>
      )}

      <div className="form-actions">
        <button type="submit" className="btn btn--primary" disabled={!canSubmit}>
          {isSubmitting ? "Analyzing..." : "Run Multimodal Analysis"}
        </button>
        <button
          type="button"
          className="btn btn--secondary"
          onClick={handleClearAll}
          disabled={isSubmitting}
        >
          Clear
        </button>
      </div>
    </form>
  );
}