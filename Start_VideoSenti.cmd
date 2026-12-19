@echo off
cd /d "%~dp0"
python -X utf8 -B tools\serve_demo.py --weights weights/continuous-smooth/model_seed_123.pkl --data data --device auto --port 8765 --open
if errorlevel 1 pause
