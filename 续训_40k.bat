@echo off
chcp 65001 >nul
title 40k 续训（过冲惩罚 w=500）
cd /d "%~dp0"

rem 如果训练因为会话关闭而中断，双击这个文件从最近的 checkpoint 继续。
rem 训练脚本每 500 步存一次 last.pt，最多损失 500 步（约 6 分钟）。

if not exist "runs\final512_os500\last.pt" (
    echo 找不到 runs\final512_os500\last.pt
    echo 如果是从零开始，请改用下面的命令（不要加 --resume）：
    echo   python src\train.py --steps 40000 --size 512 --batch 8 --style-weight 3 --lr 1e-4 --overshoot-weight 500 --sample-every 500 --out runs\final512_os500
    pause
    exit /b
)

echo 从最近的检查点继续训练...
echo 日志：runs\final512_os500.log
echo.
"C:\ProgramData\Anaconda3\envs\ada512\python.exe" -u src\train.py ^
  --resume runs\final512_os500\last.pt ^
  --steps 40000 --size 512 --batch 8 --style-weight 3 --lr 1e-4 ^
  --overshoot-weight 500 --sample-every 500 --out runs\final512_os500 ^
  >> runs\final512_os500.log 2>&1

echo.
echo 训练结束。权重在 runs\final512_os500\last.pt
pause
