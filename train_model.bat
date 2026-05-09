@echo off
cd /d %~dp0
.venv\Scripts\python.exe train.py --dataset sst --max-features 10000 --ngram 1,2
pause