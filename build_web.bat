@echo off
cd /d %~dp0web

echo 正在安装 Vue 前端依赖...
npm install

echo 正在构建 Vue 前端...
npm run build

echo 前端构建完成，输出目录：web\dist
pause