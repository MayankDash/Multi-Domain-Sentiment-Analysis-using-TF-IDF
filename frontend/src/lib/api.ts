import type { DashboardData, SentimentLabel } from "../data/mockData";

const API_BASE_URL =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ??
  "http://localhost:8000";

export type PredictResponse = {
  sentiment: SentimentLabel;
  confidence: number;
  tags: string[];
};

export type CsvUploadResponse = {
  fileName: string;
  payload: DashboardData;
};

export type BuildMode = "merged" | "twitter-only";

export type BuildDatasetResponse = {
  dataset: string;
  mode: BuildMode;
  quality: {
    rowCount: number;
    missingTextCount: number;
    duplicateCount: number;
    avgTextLength: number;
    minTextLength: number;
    maxTextLength: number;
    sentimentDistribution: Record<string, number>;
    sourceDistribution: Record<string, number>;
  };
  processedPath: string;
};

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed with status ${response.status}`);
  }

  return response.json() as Promise<T>;
}

export async function fetchDashboard(): Promise<DashboardData> {
  return requestJson<DashboardData>("/api/dashboard");
}

export async function analyzeText(
  text: string,
  source = "manual",
): Promise<PredictResponse> {
  return requestJson<PredictResponse>("/api/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ text, source }),
  });
}

export async function uploadCsvDataset(file: File): Promise<CsvUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  return requestJson<CsvUploadResponse>("/api/dashboard/upload", {
    method: "POST",
    body: formData,
  });
}

export async function buildDatasetFromRaw(
  mode: BuildMode,
): Promise<BuildDatasetResponse> {
  return requestJson<BuildDatasetResponse>(`/api/datasets/build?mode=${mode}`, {
    method: "POST",
  });
}
