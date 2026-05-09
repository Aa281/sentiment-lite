const API_BASE =
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.DEV ? "http://127.0.0.1:8000" : "");

async function requestJson(url, options = {}) {
  const response = await fetch(`${API_BASE}${url}`, options);

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `请求失败：${response.status}`);
  }

  return await response.json();
}

export async function healthCheck() {
  return await requestJson("/health");
}

export async function predictText(text, modelName = "ImprovedLR") {
  return await requestJson("/predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      text,
      model_name: modelName
    })
  });
}

export async function batchPredict(texts, modelName = "ImprovedLR") {
  return await requestJson("/batch_predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      texts,
      model_name: modelName
    })
  });
}

export async function uploadFile(file, modelName = "ImprovedLR") {
  const formData = new FormData();
  formData.append("file", file);

  return await requestJson(`/upload_csv?model_name=${encodeURIComponent(modelName)}`, {
    method: "POST",
    body: formData
  });
}

export async function getHistory(limit = 500) {
  return await requestJson(`/history?limit=${limit}`);
}

export async function getNegativeFeedback(riskLevel = "全部", limit = 200) {
  return await requestJson(
    `/negative_feedback?risk_level=${encodeURIComponent(riskLevel)}&limit=${limit}`
  );
}

export async function getReport() {
  return await requestJson("/report");
}

export async function crawlAndPredict(urls, cssSelector, modelName = "ImprovedLR") {
  return await requestJson("/crawl_and_predict", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      urls,
      css_selector: cssSelector,
      model_name: modelName
    })
  });
}