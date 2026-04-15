import {
  useEffect,
  useMemo,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import {
  dashboardData,
  type DashboardData,
  type ReviewCard,
  type SentimentLabel,
} from "./data/mockData";
import {
  analyzeText,
  buildDatasetFromRaw,
  type BuildMode,
  fetchDashboard,
  type PredictResponse,
  uploadCsvDataset,
} from "./lib/api";

const sentimentPalette: Record<SentimentLabel, string> = {
  positive: "#49d49d",
  neutral: "#f5c36d",
  negative: "#f26a6a",
};

const sentimentLabels: SentimentLabel[] = ["positive", "neutral", "negative"];

function metricValue(value: number) {
  return value > 1 ? `${value.toFixed(0)}` : `${Math.round(value * 100)}%`;
}

function App() {
  const [data, setData] = useState<DashboardData>(dashboardData);
  const [connectionState, setConnectionState] = useState<
    "loading" | "live" | "fallback"
  >("loading");
  const [statusMessage, setStatusMessage] = useState(
    "Connecting to the FastAPI backend...",
  );
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [buildingMode, setBuildingMode] = useState<BuildMode | null>(null);
  const [manualText, setManualText] = useState(
    dashboardData.reviewCards[0]?.text ?? "",
  );
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [sourceFilter, setSourceFilter] = useState("all");
  const [sentimentFilter, setSentimentFilter] = useState<
    "all" | SentimentLabel
  >("all");
  const [searchTerm, setSearchTerm] = useState("");

  useEffect(() => {
    let mounted = true;

    async function loadDashboard() {
      try {
        const payload = await fetchDashboard();
        if (!mounted) return;
        setData(payload);
        setConnectionState("live");
        setStatusMessage(
          `Live data loaded from ${payload.summary.datasetName ?? "the backend"}.`,
        );
      } catch {
        if (!mounted) return;
        setData(dashboardData);
        setConnectionState("fallback");
        setStatusMessage("Backend unavailable, using curated sample data.");
      }
    }

    void loadDashboard();

    return () => {
      mounted = false;
    };
  }, []);

  const sources = useMemo(
    () => ["all", ...data.sourceBreakdown.map((item) => item.source)],
    [data.sourceBreakdown],
  );

  const filteredReviews = useMemo(() => {
    const query = searchTerm.trim().toLowerCase();
    return data.reviewCards.filter((review) => {
      const matchesSource =
        sourceFilter === "all" || review.source === sourceFilter;
      const matchesSentiment =
        sentimentFilter === "all" || review.sentiment === sentimentFilter;
      const matchesSearch =
        !query ||
        review.text.toLowerCase().includes(query) ||
        review.tags.some((tag) => tag.includes(query));
      return matchesSource && matchesSentiment && matchesSearch;
    });
  }, [data.reviewCards, searchTerm, sentimentFilter, sourceFilter]);

  const peakTagScore = Math.max(...data.topTags.map((tag) => tag.score));

  async function refreshDashboard() {
    setConnectionState("loading");
    setStatusMessage("Refreshing live dashboard payload...");
    try {
      const payload = await fetchDashboard();
      setData(payload);
      setConnectionState("live");
      setStatusMessage(
        `Live data loaded from ${payload.summary.datasetName ?? "the backend"}.`,
      );
    } catch {
      setData(dashboardData);
      setConnectionState("fallback");
      setStatusMessage("Backend unavailable, using curated sample data.");
    }
  }

  async function handleDatasetUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedFile) {
      setStatusMessage("Choose a CSV file before uploading.");
      return;
    }

    setUploading(true);
    setStatusMessage(`Uploading ${selectedFile.name}...`);

    try {
      const response = await uploadCsvDataset(selectedFile);
      setData(response.payload);
      setConnectionState("live");
      setStatusMessage(`Loaded ${response.fileName} from the backend.`);
      setSelectedFile(null);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "CSV upload failed.";
      setStatusMessage(message);
    } finally {
      setUploading(false);
    }
  }

  async function handleManualAnalysis() {
    const text = manualText.trim();
    if (!text) {
      setPrediction(null);
      setStatusMessage("Enter a review to analyze.");
      return;
    }

    setAnalyzing(true);
    setStatusMessage("Running sentiment prediction...");

    try {
      const result = await analyzeText(text);
      setPrediction(result);
      setStatusMessage("Prediction completed.");
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Prediction failed.";
      setStatusMessage(message);
    } finally {
      setAnalyzing(false);
    }
  }

  async function handleBuildDataset(mode: BuildMode) {
    setBuildingMode(mode);
    setStatusMessage(
      mode === "twitter-only"
        ? "Training on Twitter 1.6M source sample... this may take a bit."
        : "Building merged dataset from IMDB + Amazon + Twitter...",
    );

    try {
      const buildResult = await buildDatasetFromRaw(mode);
      const payload = await fetchDashboard();
      setData(payload);
      setConnectionState("live");
      setStatusMessage(
        `Training complete (${buildResult.mode}). Rows: ${buildResult.quality.rowCount.toLocaleString()}, Accuracy: ${Math.round(
          payload.summary.modelAccuracy * 100,
        )}%`,
      );
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Dataset build failed.";
      setStatusMessage(message);
    } finally {
      setBuildingMode(null);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-lockup">
          <div className="brand-mark">TM</div>
          <div>
            <p className="eyebrow">Text Mining</p>
            <h1>Review Analysis</h1>
          </div>
        </div>

        <div className={`sidebar-card status-card ${connectionState}`}>
          <p className="sidebar-label">Backend Status</p>
          <p className="sidebar-copy">{statusMessage}</p>
          <div className="status-row">
            <span className={`status-pill ${connectionState}`}>
              {connectionState === "live" ? "live" : connectionState}
            </span>
            <button
              type="button"
              className="ghost-button"
              onClick={refreshDashboard}
            >
              Refresh
            </button>
          </div>
        </div>

        <div className="sidebar-card accent-card">
          <p className="sidebar-label">Project Positioning</p>
          <p className="sidebar-copy">
            A production-style review analysis dashboard that combines NLP
            preprocessing, TF-IDF, sentiment classification, dimensionality
            reduction, and keyword ranking.
          </p>
        </div>

        <div className="sidebar-card">
          <p className="sidebar-label">Dataset Mix</p>
          <ul className="source-list">
            {data.sourceBreakdown.map((item) => (
              <li key={item.source}>
                <span>{item.source}</span>
                <strong>{item.total}</strong>
              </li>
            ))}
          </ul>
        </div>

        <div className="sidebar-card">
          <p className="sidebar-label">Quick Filters</p>
          <div className="filter-stack">
            <label>
              Source
              <select
                value={sourceFilter}
                onChange={(event) => setSourceFilter(event.target.value)}
              >
                {sources.map((source) => (
                  <option key={source} value={source}>
                    {source}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Sentiment
              <select
                value={sentimentFilter}
                onChange={(event) =>
                  setSentimentFilter(
                    event.target.value as "all" | SentimentLabel,
                  )
                }
              >
                <option value="all">all</option>
                {sentimentLabels.map((sentiment) => (
                  <option key={sentiment} value={sentiment}>
                    {sentiment}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Search
              <input
                value={searchTerm}
                onChange={(event) => setSearchTerm(event.target.value)}
                placeholder="Search reviews or tags"
              />
            </label>
          </div>
        </div>
      </aside>

      <main className="content">
        <section className="hero">
          <div>
            <p className="eyebrow">Text Analysis Pipeline</p>
            <h2>Review sentiment analysis dashboard.</h2>
            <p className="hero-copy">
              A polished dashboard featuring NLP preprocessing, TF-IDF feature
              extraction, sentiment classification, dimensionality reduction,
              and keyword ranking.
            </p>
            <div className="hero-meta">
              <span>
                Source: {data.summary.datasetName ?? "curated sample dataset"}
              </span>
              <span>
                Connection:{" "}
                {connectionState === "live" ? "FastAPI" : "fallback mode"}
              </span>
            </div>
          </div>
          <div className="hero-panel">
            <div>
              <span>Model Accuracy</span>
              <strong>{metricValue(data.summary.modelAccuracy)}</strong>
            </div>
            <div>
              <span>Reviews</span>
              <strong>{data.summary.reviewCount.toLocaleString()}</strong>
            </div>
            <div>
              <span>Top Tags</span>
              <strong>{data.summary.tagCount}</strong>
            </div>
            <div>
              <span>Dataset</span>
              <strong>{data.summary.datasetName ?? "Sample"}</strong>
            </div>
          </div>
        </section>

        <section className="panel-grid two-up">
          <Panel
            title="Live Backend Sync"
            subtitle="FastAPI endpoints drive the dashboard state and CSV ingestion"
          >
            <div className="integration-stack">
              <div className="endpoint-list">
                <div>
                  <strong>/api/dashboard</strong>
                  <span>
                    Loads the summary, charts, tags, and review cards.
                  </span>
                </div>
                <div>
                  <strong>/api/dashboard/upload</strong>
                  <span>
                    Uploads CSV files and rebuilds the dashboard payload.
                  </span>
                </div>
                <div>
                  <strong>/api/predict</strong>
                  <span>Generates a sentiment label for a single review.</span>
                </div>
              </div>
              <button
                type="button"
                className="action-button"
                onClick={refreshDashboard}
              >
                Reload live dashboard
              </button>
              <div className="form-actions">
                <button
                  type="button"
                  className="ghost-button"
                  onClick={() => handleBuildDataset("twitter-only")}
                  disabled={buildingMode !== null}
                >
                  {buildingMode === "twitter-only"
                    ? "Training Twitter..."
                    : "Train on Twitter 1.6M"}
                </button>
                <button
                  type="button"
                  className="ghost-button"
                  onClick={() => handleBuildDataset("merged")}
                  disabled={buildingMode !== null}
                >
                  {buildingMode === "merged"
                    ? "Building Merged..."
                    : "Train on Merged"}
                </button>
              </div>
            </div>
          </Panel>

          <Panel
            title="Upload CSV Dataset"
            subtitle="Ingest a review file with text, sentiment, or rating columns"
          >
            <form className="upload-form" onSubmit={handleDatasetUpload}>
              <input
                type="file"
                accept=".csv"
                onChange={(event) =>
                  setSelectedFile(event.target.files?.[0] ?? null)
                }
              />
              <p className="upload-helper">
                Expected columns: <strong>text</strong>, <strong>review</strong>
                , or <strong>comment</strong>. Optional columns:
                <strong> sentiment</strong>, <strong>score</strong>,{" "}
                <strong>rating</strong>, and <strong>source</strong>.
              </p>
              <div className="form-actions">
                <button
                  type="submit"
                  className="action-button"
                  disabled={uploading}
                >
                  {uploading ? "Uploading..." : "Upload CSV"}
                </button>
                <span className="form-status">
                  {selectedFile ? selectedFile.name : "No file selected"}
                </span>
              </div>
            </form>
          </Panel>
        </section>

        <section className="panel-grid">
          <Panel
            title="Manual Sentiment Probe"
            subtitle="Test a single review against the live classification endpoint"
          >
            <div className="probe-grid">
              <textarea
                className="text-area"
                value={manualText}
                onChange={(event) => setManualText(event.target.value)}
                rows={5}
                placeholder="Paste a review, event comment, product feedback, or social response here..."
              />
              <div className="form-actions">
                <button
                  type="button"
                  className="action-button"
                  onClick={handleManualAnalysis}
                  disabled={analyzing}
                >
                  {analyzing ? "Analyzing..." : "Analyze review"}
                </button>
              </div>

              {prediction ? (
                <div className="prediction-card">
                  <div>
                    <span>Sentiment</span>
                    <strong
                      className={`prediction-label ${prediction.sentiment}`}
                    >
                      {prediction.sentiment}
                    </strong>
                  </div>
                  <div>
                    <span>Confidence</span>
                    <strong>{Math.round(prediction.confidence * 100)}%</strong>
                  </div>
                  <div>
                    <span>Tags</span>
                    <div className="tag-row">
                      {prediction.tags.length > 0 ? (
                        prediction.tags.map((tag) => (
                          <span key={tag}>{tag}</span>
                        ))
                      ) : (
                        <span>none</span>
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                <p className="upload-helper">
                  Run a probe to show the label, confidence, and extracted tags
                  here.
                </p>
              )}
            </div>
          </Panel>
        </section>

        <section className="metrics-grid">
          <MetricCard
            label="Positive"
            value={data.summary.positiveCount}
            tone="positive"
          />
          <MetricCard
            label="Neutral"
            value={data.summary.neutralCount}
            tone="neutral"
          />
          <MetricCard
            label="Negative"
            value={data.summary.negativeCount}
            tone="negative"
          />
          <MetricCard
            label="F1 Score"
            value={data.metrics.f1}
            tone="positive"
            formatted
          />
        </section>

        <section className="panel-grid two-up">
          <Panel
            title="Sentiment Breakdown"
            subtitle="Distribution across the full review corpus"
          >
            <DonutChart breakdown={data.sentimentBreakdown} />
            <div className="chart-legend">
              {data.sentimentBreakdown.map((item) => (
                <div key={item.label} className="legend-row">
                  <span
                    className="legend-swatch"
                    style={{ background: sentimentPalette[item.label] }}
                  />
                  <div>
                    <strong>{item.label}</strong>
                    <span>{item.share}%</span>
                  </div>
                </div>
              ))}
            </div>
          </Panel>

          <Panel
            title="Source Breakdown"
            subtitle="Cross-source balance and sentiment mix"
          >
            <div className="stacked-bars">
              {data.sourceBreakdown.map((item) => {
                const total = item.total || 1;
                return (
                  <div key={item.source} className="stacked-item">
                    <div className="stacked-head">
                      <strong>{item.source}</strong>
                      <span>{item.total}</span>
                    </div>
                    <div className="stacked-bar">
                      <span
                        style={{
                          width: `${(item.positive / total) * 100}%`,
                          background: sentimentPalette.positive,
                        }}
                      />
                      <span
                        style={{
                          width: `${(item.neutral / total) * 100}%`,
                          background: sentimentPalette.neutral,
                        }}
                      />
                      <span
                        style={{
                          width: `${(item.negative / total) * 100}%`,
                          background: sentimentPalette.negative,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </Panel>
        </section>

        <section className="panel-grid two-up">
          <Panel
            title="Pipeline"
            subtitle="From data collection to tag enrichment"
          >
            <div className="pipeline-timeline">
              {data.pipelineStages.map((stage, index) => (
                <div key={stage.name} className="pipeline-step">
                  <div className="step-badge">0{index + 1}</div>
                  <div>
                    <h3>{stage.name}</h3>
                    <p>{stage.detail}</p>
                  </div>
                </div>
              ))}
            </div>
          </Panel>

          <Panel
            title="Dimensionality Reduction"
            subtitle={data.dimensionalityReduction.method}
          >
            <ScatterPlot points={data.dimensionalityReduction.points} />
            <div className="mini-metrics">
              <div>
                <span>Precision</span>
                <strong>{metricValue(data.metrics.precision)}</strong>
              </div>
              <div>
                <span>Recall</span>
                <strong>{metricValue(data.metrics.recall)}</strong>
              </div>
              <div>
                <span>F1</span>
                <strong>{metricValue(data.metrics.f1)}</strong>
              </div>
            </div>
          </Panel>
        </section>

        <section className="panel-grid two-up">
          <Panel
            title="Top Tags"
            subtitle="Ranked keywords and enrichment signals"
          >
            <div className="tag-cloud">
              {data.topTags.map((tag) => (
                <div
                  key={tag.tag}
                  className="tag-pill"
                  style={{ opacity: 0.55 + tag.score / peakTagScore / 2 }}
                >
                  <span>{tag.tag}</span>
                  <small>{tag.score.toFixed(3)}</small>
                </div>
              ))}
            </div>
          </Panel>

          <Panel title="Model Report" subtitle="Classification snapshot">
            <pre className="report-block">{data.modelReport}</pre>
          </Panel>
        </section>

        <section className="panel-grid">
          <Panel
            title="Review Explorer"
            subtitle={`${filteredReviews.length} reviews match the current filters`}
          >
            <div className="review-grid">
              {filteredReviews.map((review) => (
                <ReviewCardView key={review.id} review={review} />
              ))}
            </div>
          </Panel>
        </section>
      </main>
    </div>
  );
}

function MetricCard({
  label,
  value,
  tone,
  formatted = false,
}: {
  label: string;
  value: number;
  tone: SentimentLabel;
  formatted?: boolean;
}) {
  return (
    <article className="metric-card">
      <span>{label}</span>
      <strong style={{ color: sentimentPalette[tone] }}>
        {formatted ? metricValue(value) : value.toLocaleString()}
      </strong>
    </article>
  );
}

function Panel({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: ReactNode;
}) {
  return (
    <article className="panel-card">
      <header className="panel-header">
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
      </header>
      {children}
    </article>
  );
}

function ReviewCardView({ review }: { review: ReviewCard }) {
  return (
    <article className="review-card">
      <div className="review-topline">
        <span className={`chip ${review.sentiment}`}>{review.sentiment}</span>
        <span className="review-source">{review.source}</span>
      </div>
      <p>{review.text}</p>
      <div className="review-footer">
        <strong>{Math.round(review.confidence * 100)}% confidence</strong>
        <div className="tag-row">
          {review.tags.map((tag) => (
            <span key={tag}>{tag}</span>
          ))}
        </div>
      </div>
    </article>
  );
}

function DonutChart({
  breakdown,
}: {
  breakdown: DashboardData["sentimentBreakdown"];
}) {
  const circumference = 2 * Math.PI * 42;
  let offset = 0;

  return (
    <div className="donut-shell">
      <svg viewBox="0 0 120 120" aria-label="Sentiment donut chart">
        <circle cx="60" cy="60" r="42" className="donut-track" />
        {breakdown.map((item) => {
          const length =
            circumference *
            (item.value /
              breakdown.reduce((sum, current) => sum + current.value, 0));
          const segment = (
            <circle
              key={item.label}
              cx="60"
              cy="60"
              r="42"
              className="donut-segment"
              style={{
                stroke: sentimentPalette[item.label],
                strokeDasharray: `${length} ${circumference - length}`,
                strokeDashoffset: -offset,
              }}
            />
          );
          offset += length;
          return segment;
        })}
        <text x="60" y="58" className="donut-label">
          Sentiment
        </text>
        <text x="60" y="74" className="donut-value">
          100%
        </text>
      </svg>
    </div>
  );
}

function ScatterPlot({
  points,
}: {
  points: DashboardData["dimensionalityReduction"]["points"];
}) {
  const minX = Math.min(...points.map((point) => point.x));
  const maxX = Math.max(...points.map((point) => point.x));
  const minY = Math.min(...points.map((point) => point.y));
  const maxY = Math.max(...points.map((point) => point.y));

  const scale = (
    value: number,
    min: number,
    max: number,
    outputMin: number,
    outputMax: number,
  ) => {
    if (max === min) return (outputMin + outputMax) / 2;
    return outputMin + ((value - min) / (max - min)) * (outputMax - outputMin);
  };

  return (
    <div className="scatter-shell">
      <svg
        viewBox="0 0 320 220"
        aria-label="Dimensionality reduction scatter plot"
      >
        <line x1="25" y1="110" x2="295" y2="110" className="axis-line" />
        <line x1="160" y1="20" x2="160" y2="200" className="axis-line" />
        {points.map((point, index) => (
          <circle
            key={`${point.label}-${index}`}
            cx={scale(point.x, minX, maxX, 40, 280)}
            cy={scale(point.y, minY, maxY, 180, 40)}
            r="7"
            fill={sentimentPalette[point.label]}
            opacity="0.95"
          />
        ))}
      </svg>
    </div>
  );
}

export default App;
