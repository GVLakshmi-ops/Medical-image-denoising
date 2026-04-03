@echo off
echo Installing dependencies...
python -m pip install -r requirements.txt
echo.
echo Starting Medical Image Denoising System...
python app.py
pause
