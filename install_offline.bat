@echo off
cd /d %~dp0

echo 正在创建虚拟环境...
python -m venv .venv

echo 正在安装离线依赖...
.venv\Scripts\python.exe -m pip install --no-index --find-links=wheelhouse -r requirements.txt

echo 离线依赖安装完成。
pause