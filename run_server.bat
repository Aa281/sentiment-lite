@echo off
cd /d %~dp0

echo 正在启动 Sentiment Lite 后端服务...
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

pause