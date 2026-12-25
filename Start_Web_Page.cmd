@echo off
title Video Recommendation System - keep this window open
echo Start MySQL first with E:\MySQL\1_Start_MySQL.cmd
echo Then open http://127.0.0.1:5050 in your browser. Press Ctrl+C here to stop.
cd /d "%~dp0"
python 4_app.py
pause
