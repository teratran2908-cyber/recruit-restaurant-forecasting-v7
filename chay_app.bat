@echo off
cd /d "%~dp0"
if not exist .venv python -m venv .venv || goto loi
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt -r requirements-pipeline.txt || goto loi
python -m streamlit run app.py
goto :eof
:loi
echo Cai dat khong thanh cong. Hay chup man hinh loi nay.
pause
