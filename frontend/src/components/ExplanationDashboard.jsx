function formatPercent(value) {
  const num = Number(value ?? 0);
  return `${Math.round(Math.min(1, Math.max(0, num)) * 100)}%`;
}

function getRiskTone(riskLevel) {
  if (riskLevel === "HIGH_RISK") return "high";
  if (riskLevel === "MEDIUM_RISK") return "medium";
  return "low";
}

export default function ExplanationDashboard({ result }) {
  if (!result) {
    return (
      <section className="card results-empty">
        <h2>Explainability Output</h2>
        <p className="muted">
          Submit a claim, an image, or both to inspect the fused risk score, modality
          contributions, salient text tokens, OCR text, and CLIP visual-text alignment.
        </p>
      </section>
    );
  }

  const {
    input_mode,
    risk_score = 0,
    risk_level = "LOW_RISK",
    text_analysis = {},
    image_text_alignment = {},
    ocr = {},
    explanation = {},
  } = result;

  const tone = getRiskTone(risk_level);
  const contributions = explanation.modality_contributions || {};
  const textContrib = contributions.text || {};
  const imageContrib = contributions.image_text_alignment || {};
  const highlightedTokens = explanation.highlighted_tokens || [];
  const ocrSummary = explanation.ocr_summary || {};
  const alignmentDetails = explanation.alignment_details || {};
  const ocrBlocks = ocr.blocks || [];

  return (
    <section className="results-stack">
      {/* Overall Risk & Plain-English Summary */}
      <div className="card">
        <div className="risk-header">
          <div>
            <span className="eyebrow">Mode: {input_mode || "unknown"}</span>
            <h2>Overall Risk Assessment</h2>
          </div>
          <span className={`risk-badge risk-badge--${tone}`}>
            {risk_level.replace("_", " ")}
          </span>
        </div>

        <div className="gauge">
          <div className="gauge__top">
            <span>Fused Risk Score</span>
            <strong>
              {Number(risk_score).toFixed(4)} ({formatPercent(risk_score)})
            </strong>
          </div>
          <div className="gauge__track">
            <div
              className={`gauge__fill gauge__fill--${tone}`}
              style={{ width: formatPercent(risk_score) }}
            />
          </div>
        </div>

        <p className="summary-text">
          {explanation.summary || "No explanation summary returned."}
        </p>
      </div>

      {/* Modality Contributions */}
      <div className="card">
        <h3>Modality Contributions</h3>
        <div className="modality-grid">
          <div className="modality-box">
            <div className="modality-box__head">
              <strong>Text Claim Classifier (BERT)</strong>
              <span className="pill">{text_analysis.label || "N/A"}</span>
            </div>
            <p className="muted">
              Active: {textContrib.active ? "Yes" : "No"} · Weight:{" "}
              {Number(textContrib.weight ?? 0).toFixed(2)} · Raw Score:{" "}
              {Number(textContrib.raw_score ?? 0).toFixed(4)}
            </p>
            <div className="mini-bar">
              <div
                className="mini-bar__fill"
                style={{ width: formatPercent(textContrib.weighted_contribution) }}
              />
            </div>
            <p className="stat-caption">
              Weighted contribution: {Number(textContrib.weighted_contribution ?? 0).toFixed(4)}
            </p>
          </div>

          <div className="modality-box">
            <div className="modality-box__head">
              <strong>Image-Text Alignment (CLIP)</strong>
              <span className="pill">
                {image_text_alignment.alignment_label || "N/A"}
              </span>
            </div>
            <p className="muted">
              Active: {imageContrib.active ? "Yes" : "No"} · Weight:{" "}
              {Number(imageContrib.weight ?? 0).toFixed(2)} · Mismatch:{" "}
              {Number(imageContrib.raw_score ?? 0).toFixed(4)}
            </p>
            <div className="mini-bar">
              <div
                className="mini-bar__fill mini-bar__fill--alt"
                style={{ width: formatPercent(imageContrib.weighted_contribution) }}
              />
            </div>
            <p className="stat-caption">
              Weighted contribution: {Number(imageContrib.weighted_contribution ?? 0).toFixed(4)}
            </p>
          </div>
        </div>
      </div>

      {/* Token Salience & CLIP Details */}
      <div className="two-col">
        <div className="card">
          <h3>Influential Tokens (Salience)</h3>
          <p className="muted">
            Classifier confidence: {Number(text_analysis.confidence ?? 0).toFixed(4)} · Model:{" "}
            <code>{text_analysis.model_name || "bert-base-uncased"}</code>
          </p>

          {highlightedTokens.length > 0 ? (
            <div className="token-list">
              {highlightedTokens.map((item, idx) => (
                <div key={`${item.token}-${idx}`} className="token-chip">
                  <span className="token-chip__word">{item.token}</span>
                  <span className="token-chip__score">
                    {Number(item.score ?? 0).toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="muted">No token salience scores available for this input.</p>
          )}
        </div>

        <div className="card">
          <h3>CLIP Alignment Details</h3>
          <dl className="kv-list">
            <div>
              <dt>Alignment Label</dt>
              <dd>{alignmentDetails.alignment_label || image_text_alignment.alignment_label || "N/A"}</dd>
            </div>
            <div>
              <dt>Cosine Similarity</dt>
              <dd>{Number(alignmentDetails.similarity ?? image_text_alignment.similarity ?? 0).toFixed(4)}</dd>
            </div>
            <div>
              <dt>Mismatch Score</dt>
              <dd>{Number(alignmentDetails.mismatch_score ?? image_text_alignment.mismatch_score ?? 0).toFixed(4)}</dd>
            </div>
            <div>
              <dt>Compared Text</dt>
              <dd className="kv-list__wrap">
                {alignmentDetails.compared_text || "None"}
              </dd>
            </div>
          </dl>
        </div>
      </div>

      {/* OCR Extracted Text & Blocks */}
      <div className="card">
        <div className="card__header">
          <h3>OCR Extraction (EasyOCR)</h3>
          <span className="muted">
            {ocrSummary.char_count ?? ocr.char_count ?? 0} chars ·{" "}
            {ocrSummary.block_count ?? ocrBlocks.length} blocks
          </span>
        </div>

        <p className="ocr-text">
          {ocr.extracted_text ? ocr.extracted_text : "No readable text detected in image."}
        </p>

        {ocrBlocks.length > 0 && (
          <div className="blocks-table-wrap">
            <table className="blocks-table">
              <thead>
                <tr>
                  <th>Block Text</th>
                  <th>Confidence</th>
                  <th>Box</th>
                </tr>
              </thead>
              <tbody>
                {ocrBlocks.map((blk, i) => (
                  <tr key={i}>
                    <td>{blk.text}</td>
                    <td>{formatPercent(blk.confidence)}</td>
                    <td>
                      <code>{JSON.stringify(blk.bbox)}</code>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  );
}