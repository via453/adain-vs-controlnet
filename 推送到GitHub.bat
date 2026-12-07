@echo off
chcp 65001 >nul
title 推送到 GitHub
cd /d "%~dp0"

rem 你的 cmd 里没有 git（WorkBuddy 自带的 PortableGit 不在系统 PATH），所以这里写死路径。
rem 如果哪天命令报"找不到 git"，把下面这行改成 `where git` 能找到的路径即可。
set "GIT=D:\wb\WorkBuddy\resources\vendor\PortableGit\mingw64\bin\git.exe"

if not exist "%GIT%" (
    echo [错误] 找不到 git：
    echo   %GIT%
    echo.
    echo 如果你装了独立版 Git，把本文件里的 GIT= 改成它的路径，例如：
    echo   set "GIT=C:\Program Files\Git\cmd\git.exe"
    echo.
    pause
    exit /b 1
)

echo ============================================
echo   推送到 github.com/via453/adain-vs-controlnet
echo ============================================
echo.
"%GIT%" remote -v
echo.
echo 即将推送分支 main。如果弹出登录窗口，登录 via453 账号即可。
echo.
"%GIT%" push -u origin main
if errorlevel 1 (
    echo.
    echo [推送失败] 常见原因：
    echo   1) GitHub 上该仓库已自动创建了 README.md，导致分支历史不一致
    echo      -^> 先执行： "%GIT%" pull --rebase origin main
    echo      -^> 或者（新仓库可接受）： "%GIT%" push -f origin main
    echo   2) 登录窗口被取消或账号密码错误
    echo   3) 网络问题，重试一次
) else (
    echo.
    echo [成功] 打开 https://github.com/via453/adain-vs-controlnet 查看
)
echo.
pause
