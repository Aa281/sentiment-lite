# Sentiment Lite 智能评论情感分析平台部署说明

## 1. 项目简介

Sentiment Lite 是一个面向电商评论、客服文本、用户反馈和社交媒体短文本的轻量级情感分析平台，支持单条文本分析、批量文件分析、负面反馈筛选、风险分级、报告导出、自动抓取和本地离线部署。

系统采用：

- Vue 前端
- FastAPI 后端
- Streamlit 管理端
- TF-IDF + 轻量级机器学习模型
- 本地 pkl 模型文件

---

## 2. 项目目录

```text
sentiment-lite/
├── api/                    # FastAPI 后端接口
├── business/               # 业务逻辑：风险分级、报告、历史记录
├── crawler/                # 自动抓取与 CSV 导入
├── data/                   # 数据、历史记录、报告、上传文件
├── datasets/               # 训练数据加载
├── features/               # TF-IDF 与情感统计特征
├── preprocessing/          # 文本清洗
├── saved_models/           # 已训练模型
├── scripts/                # 数据转换脚本
├── utils/                  # 模型预测工具
├── web/                    # Vue 前端
├── app.py                  # Streamlit 管理端
├── train.py                # 模型训练入口
├── config.py               # 全局配置
└── requirements.txt        # Python 依赖
```

---

## 3. 环境要求
- Windows 10 / Windows 11
- Python 3.12
- Node.js LTS
- npm
- 推荐内存：8GB 及以上

---

### 4. Python 依赖安装

在项目根目录执行：
```text
cd D:\sentiment-lite
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
如果没有虚拟环境，先创建：
```text
cd D:\sentiment-lite
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

### 5. 模型训练
如果 saved_models/ 中已经存在以下文件，可以跳过此步骤：
```text
lr_model.pkl
improved_lr_model.pkl
tfidf_vectorizer.pkl
```
重新训练模型：
```text
cd D:\sentiment-lite
.\.venv\Scripts\python.exe train.py --dataset sst --max-features 10000 --ngram 1,2
```
训练完成后会生成：
```text
saved_models/lr_model.pkl
saved_models/improved_lr_model.pkl
saved_models/tfidf_vectorizer.pkl
saved_models/training_metrics.csv
```

---

### 6. 启动 FastAPI 后端
```text
cd D:\sentiment-lite
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
接口文档地址：
```text
http://127.0.0.1:8000/docs
```

---

### 7. 启动 Vue 前端开发模式
另开一个 PowerShell：
```text
cd D:\sentiment-lite\web
npm install
npm run dev
```
访问：
```text
http://127.0.0.1:5173
```

---

### 8. 构建 Vue 前端生产版本
```text
cd D:\sentiment-lite\web
npm run build
```
构建完成后生成：
```text
web/dist/
```
如果 FastAPI 已配置静态托管，可以通过：
```text
http://127.0.0.1:8000/ui/
```
访问正式前端。

---

### 9. 启动 Streamlit 管理端
Streamlit 管理端用于快速演示和内部调试：
```text
cd D:\sentiment-lite
.\.venv\Scripts\python.exe -m streamlit run app.py
```
访问：
```text
http://localhost:8501
```

---

### 10. 自动抓取说明
自动抓取模块位于：
```text
crawler/
```
主要包括：
```text
web_crawler.py      # 网页文本抓取
csv_importer.py     # CSV / Excel 文件导入
scheduler.py        # 定时任务
```
注意：
- 仅抓取允许访问的公开网页或企业内网页面
- 不绕过登录、验证码或反爬限制
- 不进行高频请求
- 离线环境下只能读取本地文件或企业内网数据

---

### 11. 离线部署说明
##### 11.1 准备离线依赖

在联网电脑上执行：
```text
cd D:\sentiment-lite
mkdir wheelhouse
.\.venv\Scripts\python.exe -m pip download -r requirements.txt -d wheelhouse
```
#### 11.2 离线安装

在目标电脑上执行：
```text
cd D:\sentiment-lite
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links=wheelhouse -r requirements.txt
```

---

### 12. 常用启动命令
后端
```text
cd D:\sentiment-lite
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Vue 前端
```text
cd D:\sentiment-lite\web
npm run dev
```
Streamlit 管理端
```text
cd D:\sentiment-lite
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

### 13. 常见问题
#### 13.1 npm 不是可识别命令

说明未安装 Node.js，安装 Node.js LTS 后重新打开 PowerShell。

#### 13.2 uvicorn 模块不存在

执行：
```text
.\.venv\Scripts\python.exe -m pip install uvicorn[standard] fastapi
````
#### 13.3 模型版本警告

如果出现 scikit-learn 版本不一致警告，重新训练模型：
```text
cd D:\sentiment-lite
del saved_models\*.pkl
del saved_models\training_metrics.csv
.\.venv\Scripts\python.exe train.py --dataset sst --max-features 10000 --ngram 1,2
```
#### 13.4 Vue 页面无法连接 API

确认 FastAPI 后端已启动，并访问：
```text
http://127.0.0.1:8000/docs
```
---

### 14. 商业化定位

Sentiment Lite 可用于：

- 电商评论情感分析
- 客服文本负面预警
- 用户反馈整理
- 社交媒体短文本分析
- 本地化轻量级舆情监测
- 中小团队低成本私有化部署

然后你可以继续新建这几个脚本：

```text
build_web.bat
run_server.bat
open_ui.bat
install_offline.bat
```
---
