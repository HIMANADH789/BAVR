@echo off
REM ============================================================
REM BAVR Experiment Resume Script
REM ============================================================
REM Usage: Double-click or run from Command Prompt
REM This resumes run_454ba316 from checkpoint (24/40 done)
REM It runs as a detached background process with logs.
REM ============================================================

cd /d "%~dp0"

REM Set environment
set LLM_PROVIDER=openrouter
set LLM_MODE=real
set LLM_MAX_RETRIES=5
set LLM_BACKOFF_SECONDS=5.0

echo Starting BAVR experiment resume (run_454ba316)...
echo Logs will be in: BAVR\runs\run_454ba316\stdout.log
echo.

start /b python -m experiments.run --experiment full --mode real --run-id run_454ba316 --tasks 5

echo Background process launched!
echo Check progress with:
echo   type runs\run_454ba316\status.json
echo   type runs\run_454ba316\stdout.log
echo.
echo To stop: python -m experiments.stop --run-id run_454ba316
pause
