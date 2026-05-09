<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="logo">SL</div>
        <div>
          <h1>Sentiment Lite</h1>
          <p>智能评论情感分析平台</p>
        </div>
      </div>

      <div class="model-box">
        <label>选择模型</label>
        <select v-model="modelName">
          <option value="ImprovedLR">改进的LR</option>
          <option value="LogisticRegression">逻辑回归</option>
        </select>
      </div>

      <nav class="nav">
        <button
          v-for="item in navItems"
          :key="item.key"
          :class="{ active: currentPage === item.key }"
          @click="switchPage(item.key)"
        >
          {{ item.label }}
        </button>
      </nav>

      <div class="sidebar-tip">
        面向电商评论、客服文本、用户反馈和社交媒体短文本的轻量级情绪识别与负面预警工具。
      </div>
    </aside>

    <main class="main">
      <header class="topbar">
        <div>
          <h2>{{ pageTitle }}</h2>
          <p>{{ pageSubtitle }}</p>
        </div>

        <div class="api-status" :class="{ ok: apiOnline, error: !apiOnline }">
          {{ apiOnline ? "API 已连接" : "API 未连接" }}
        </div>
      </header>

      <section v-if="currentPage === 'dashboard'" class="page">
        <div class="cards">
          <div class="card">
            <span>分析文本总数</span>
            <strong>{{ metrics.total }}</strong>
          </div>
          <div class="card">
            <span>正面数量</span>
            <strong>{{ metrics.positive }}</strong>
          </div>
          <div class="card">
            <span>负面数量</span>
            <strong>{{ metrics.negative }}</strong>
          </div>
          <div class="card">
            <span>负面占比</span>
            <strong>{{ percent(metrics.negative_ratio) }}</strong>
          </div>
          <div class="card">
            <span>高风险负面</span>
            <strong>{{ metrics.high_risk }}</strong>
          </div>
          <div class="card">
            <span>中风险负面</span>
            <strong>{{ metrics.medium_risk }}</strong>
          </div>
          <div class="card">
            <span>平均置信度</span>
            <strong>{{ numberText(metrics.avg_confidence) }}</strong>
          </div>
          <div class="card">
            <span>平均推理耗时</span>
            <strong>{{ numberText(metrics.avg_latency) }} ms</strong>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h3>最近历史记录</h3>
            <button @click="loadDashboard">刷新</button>
          </div>

          <DataTable :rows="historyRows" />
        </div>
      </section>

      <section v-if="currentPage === 'single'" class="page">
        <div class="panel">
          <h3>单条文本情感分析</h3>

          <textarea
            v-model="singleText"
            rows="7"
            placeholder="请输入用户评论、客服记录或社交媒体文本..."
          />

          <button class="primary" :disabled="loading || !singleText.trim()" @click="handleSinglePredict">
            {{ loading ? "分析中..." : "开始分析" }}
          </button>
        </div>

        <div v-if="singleResult" class="result-grid">
          <div class="result-card">
            <span>情感结果</span>
            <strong :class="labelClass(singleResult.label)">{{ singleResult.label }}</strong>
          </div>
          <div class="result-card">
            <span>置信度</span>
            <strong>{{ numberText(singleResult.confidence) }}</strong>
          </div>
          <div class="result-card">
            <span>风险等级</span>
            <strong>{{ singleResult.risk_level }}</strong>
          </div>
          <div class="result-card">
            <span>推理耗时</span>
            <strong>{{ numberText(singleResult.latency_ms) }} ms</strong>
          </div>
        </div>

        <div v-if="singleResult" class="panel">
          <h3>业务处理建议</h3>
          <p class="suggestion">{{ singleResult.suggestion }}</p>

          <h3>清洗后文本</h3>
          <pre>{{ singleResult.cleaned_text }}</pre>
        </div>
      </section>

      <section v-if="currentPage === 'batch'" class="page">
        <div class="panel">
          <h3>批量文件分析</h3>
          <p class="muted">支持 CSV / Excel 文件，文件中需要包含 text 列。</p>

          <input type="file" accept=".csv,.xlsx,.xls" @change="handleFileChange" />

          <button class="primary" :disabled="loading || !selectedFile" @click="handleUpload">
            {{ loading ? "分析中..." : "上传并分析" }}
          </button>
        </div>

        <div v-if="batchRows.length" class="panel">
          <div class="panel-header">
            <h3>批量分析结果</h3>
            <button @click="downloadCsv(batchRows, 'sentiment_analysis_results.csv')">
              下载 CSV
            </button>
          </div>

          <DataTable :rows="batchRows" />
        </div>
      </section>

      <section v-if="currentPage === 'negative'" class="page">
        <div class="panel">
          <div class="panel-header">
            <h3>负面反馈中心</h3>
            <div class="inline-control">
              <label>风险筛选</label>
              <select v-model="riskFilter" @change="loadNegativeRows">
                <option value="全部">全部</option>
                <option value="高风险">高风险</option>
                <option value="中风险">中风险</option>
                <option value="低风险">低风险</option>
              </select>
              <button @click="loadNegativeRows">刷新</button>
            </div>
          </div>

          <DataTable :rows="negativeRows" />

          <button
            v-if="negativeRows.length"
            @click="downloadCsv(negativeRows, 'negative_feedback.csv')"
          >
            下载负面反馈清单
          </button>
        </div>
      </section>

      <section v-if="currentPage === 'report'" class="page">
        <div class="panel">
  <div class="panel-header">
    <div>
      <h3>分析报告</h3>
      <p class="muted">系统根据历史分析结果自动生成业务摘要与负面反馈清单。</p>
    </div>
    <div>
      <button @click="loadReport">刷新报告</button>
      <button @click="downloadReport">下载 Markdown</button>
    </div>
  </div>

  <div class="report-document">
    <article class="markdown-report" v-html="reportHtml"></article>
  </div>
</div>
      </section>

      <section v-if="currentPage === 'crawler'" class="page">
        <div class="panel">
          <h3>网页文本抓取与分析</h3>
          <p class="muted">
            仅用于允许抓取的公开网页或企业内网页面，不绕过登录、验证码和反爬限制。
          </p>

          <label>网页 URL，每行一个</label>
          <textarea
            v-model="crawlerUrls"
            rows="5"
            placeholder="https://example.com/comments"
          />

          <label>CSS 选择器</label>
          <input
            v-model="cssSelector"
            placeholder=".comment, .review-text, article p"
          />

          <button class="primary" :disabled="loading || !crawlerUrls.trim() || !cssSelector.trim()" @click="handleCrawler">
            {{ loading ? "抓取分析中..." : "开始抓取并分析" }}
          </button>
        </div>

        <div v-if="crawlerRows.length" class="panel">
          <div class="panel-header">
            <h3>抓取分析结果</h3>
            <button @click="downloadCsv(crawlerRows, 'crawler_results.csv')">
              下载 CSV
            </button>
          </div>

          <DataTable :rows="crawlerRows" />
        </div>
      </section>

      <section v-if="currentPage === 'about'" class="page">
        <div class="panel">
          <h3>系统说明</h3>
          <p>
            Sentiment Lite 是一个面向电商评论、客服文本、用户反馈和社交媒体短文本的轻量级情绪识别与负面预警平台。
          </p>

          <ul>
            <li>单条文本情感分析</li>
            <li>CSV / Excel 批量分析</li>
            <li>负面反馈风险分级</li>
            <li>历史记录与报告导出</li>
            <li>自动抓取与定时任务扩展</li>
            <li>FastAPI 后端 + Vue 前端</li>
          </ul>
        </div>
      </section>

      <div v-if="errorMessage" class="error-box">
        {{ errorMessage }}
      </div>
    </main>
  </div>
</template>

<script setup>
import { computed, defineComponent, h, onMounted, ref } from "vue";
import MarkdownIt from "markdown-it";
import {
  crawlAndPredict,
  getHistory,
  getNegativeFeedback,
  getReport,
  healthCheck,
  predictText,
  uploadFile
} from "./api/sentiment";

const currentPage = ref("dashboard");
const modelName = ref("ImprovedLR");
const apiOnline = ref(false);
const loading = ref(false);
const errorMessage = ref("");

const singleText = ref("");
const singleResult = ref(null);

const selectedFile = ref(null);
const batchRows = ref([]);

const historyRows = ref([]);
const negativeRows = ref([]);
const riskFilter = ref("全部");

const reportText = ref("");

const markdownRenderer = new MarkdownIt({
  html: false,
  linkify: true,
  breaks: true
});

const reportHtml = computed(() => {
  return markdownRenderer.render(reportText.value || "");
});

const crawlerUrls = ref("");
const cssSelector = ref("");
const crawlerRows = ref([]);

const metrics = ref({
  total: 0,
  positive: 0,
  negative: 0,
  negative_ratio: 0,
  high_risk: 0,
  medium_risk: 0,
  avg_confidence: null,
  avg_latency: null
});

const navItems = [
  { key: "dashboard", label: "业务仪表盘" },
  { key: "single", label: "单条文本分析" },
  { key: "batch", label: "批量文件分析" },
  { key: "negative", label: "负面反馈中心" },
  { key: "report", label: "报告导出" },
  { key: "crawler", label: "自动抓取" },
  { key: "about", label: "系统说明" }
];

const pageTitle = computed(() => {
  const item = navItems.find((nav) => nav.key === currentPage.value);
  return item ? item.label : "Sentiment Lite";
});

const pageSubtitle = computed(() => {
  const map = {
    dashboard: "查看整体情绪分布、负面占比和高风险反馈情况",
    single: "输入一条文本，实时识别情感倾向和风险等级",
    batch: "上传 CSV 或 Excel 文件，批量完成情绪识别",
    negative: "集中查看并导出高优先级负面反馈",
    report: "生成可交付的 Markdown 情感分析报告",
    crawler: "从指定网页抓取文本并自动分析",
    about: "系统定位、功能与部署说明"
  };

  return map[currentPage.value] || "";
});

const DataTable = defineComponent({
  props: {
    rows: {
      type: Array,
      default: () => []
    }
  },
  setup(props) {
    return () => {
      if (!props.rows.length) {
        return h("div", { class: "empty" }, "暂无数据");
      }

      const preferredColumns = [
        "created_at",
        "source",
        "source_url",
        "original_text",
        "cleaned_text",
        "label",
        "true_label",
        "confidence",
        "risk_level",
        "suggestion",
        "latency_ms"
      ];

      const allKeys = Object.keys(props.rows[0]);
      const columns = preferredColumns.filter((key) => allKeys.includes(key));

      for (const key of allKeys) {
        if (!columns.includes(key)) {
          columns.push(key);
        }
      }

      return h("div", { class: "table-wrap" }, [
        h("table", { class: "data-table" }, [
          h("thead", [
            h(
              "tr",
              columns.map((col) => h("th", col))
            )
          ]),
          h(
            "tbody",
            props.rows.slice(0, 300).map((row) =>
              h(
                "tr",
                columns.map((col) =>
                  h(
                    "td",
                    {
                      title: row[col] == null ? "" : String(row[col])
                    },
                    row[col] == null ? "" : String(row[col])
                  )
                )
              )
            )
          )
        ])
      ]);
    };
  }
});

function switchPage(page) {
  currentPage.value = page;
  errorMessage.value = "";

  if (page === "dashboard") {
    loadDashboard();
  }

  if (page === "negative") {
    loadNegativeRows();
  }

  if (page === "report") {
    loadReport();
  }
}

function numberText(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "N/A";
  }

  return Number(value).toFixed(4);
}

function percent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "0.00%";
  }

  return `${(Number(value) * 100).toFixed(2)}%`;
}

function labelClass(label) {
  if (label === "Positive") {
    return "positive";
  }

  if (label === "Negative") {
    return "negative";
  }

  return "";
}

function setError(error) {
  errorMessage.value = error?.message || String(error);
}

async function checkApi() {
  try {
    await healthCheck();
    apiOnline.value = true;
  } catch (error) {
    apiOnline.value = false;
    setError(error);
  }
}

async function loadDashboard() {
  try {
    const data = await getHistory(500);
    historyRows.value = data.results || [];
    metrics.value = data.metrics || metrics.value;
  } catch (error) {
    setError(error);
  }
}

async function handleSinglePredict() {
  loading.value = true;
  errorMessage.value = "";

  try {
    singleResult.value = await predictText(singleText.value, modelName.value);
    await loadDashboard();
  } catch (error) {
    setError(error);
  } finally {
    loading.value = false;
  }
}

function handleFileChange(event) {
  selectedFile.value = event.target.files?.[0] || null;
}

async function handleUpload() {
  if (!selectedFile.value) {
    return;
  }

  loading.value = true;
  errorMessage.value = "";

  try {
    const data = await uploadFile(selectedFile.value, modelName.value);
    batchRows.value = data.results || [];
    await loadDashboard();
  } catch (error) {
    setError(error);
  } finally {
    loading.value = false;
  }
}

async function loadNegativeRows() {
  try {
    const data = await getNegativeFeedback(riskFilter.value, 300);
    negativeRows.value = data.results || [];
  } catch (error) {
    setError(error);
  }
}

async function loadReport() {
  try {
    const data = await getReport();
    reportText.value = data.report || "";
  } catch (error) {
    setError(error);
  }
}

function downloadReport() {
  const blob = new Blob([reportText.value], {
    type: "text/markdown;charset=utf-8"
  });

  triggerDownload(blob, "sentiment_analysis_report.md");
}

async function handleCrawler() {
  loading.value = true;
  errorMessage.value = "";

  const urls = crawlerUrls.value
    .split("\n")
    .map((url) => url.trim())
    .filter(Boolean);

  try {
    const data = await crawlAndPredict(urls, cssSelector.value, modelName.value);
    crawlerRows.value = data.results || [];
    await loadDashboard();
  } catch (error) {
    setError(error);
  } finally {
    loading.value = false;
  }
}

function downloadCsv(rows, filename) {
  if (!rows.length) {
    return;
  }

  const columns = Object.keys(rows[0]);
  const header = columns.join(",");
  const body = rows
    .map((row) =>
      columns
        .map((col) => {
          const value = row[col] == null ? "" : String(row[col]);
          return `"${value.replaceAll('"', '""')}"`;
        })
        .join(",")
    )
    .join("\n");

  const csv = `\ufeff${header}\n${body}`;
  const blob = new Blob([csv], {
    type: "text/csv;charset=utf-8"
  });

  triggerDownload(blob, filename);
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = filename;
  link.click();

  URL.revokeObjectURL(url);
}

onMounted(async () => {
  await checkApi();
  await loadDashboard();
});
</script>