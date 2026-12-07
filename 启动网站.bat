@echo off
chcp 65001 >nul
title 风格迁移对照演示
cd /d "%~dp0"

echo ============================================
echo   图像风格迁移 · A/B 对照演示
echo ============================================
echo.

rem 如果端口已被占用，直接打开浏览器，不重复启动
netstat -ano | findstr ":8000" | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo 服务已在运行，直接打开浏览器...
    start "" http://127.0.0.1:8000
    timeout /t 2 >nul
    exit /b
)

echo 正在启动服务（首次约 5 秒）...
start "风格迁移服务" /min "C:\ProgramData\Anaconda3\envs\ada512\python.exe" web\server.py
timeout /t 6 >nul
start "" http://127.0.0.1:8000

echo.
echo 已打开 http://127.0.0.1:8000
echo 报告页：/
echo 演示页：/demo.html
echo.
echo 关闭本窗口不会停服务；要停服务请在任务管理器结束 python.exe，
echo 或运行同目录的「停止网站.bat」。
timeout /t 5 >nul
