@echo off
chcp 65001 >nul
title 停止风格迁移服务

echo 正在查找占用 8000 端口的进程...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo 结束进程 PID %%p
    taskkill /F /PID %%p >nul 2>&1
    taskkill /F /T /PID %%p >nul 2>&1
)

rem B 组 worker 是服务拉起的子进程，一并清掉
tasklist | findstr /i "python.exe" >nul
echo.
echo 已尝试停止。若端口仍被占用，请在任务管理器手动结束对应 python.exe
timeout /t 4 >nul
