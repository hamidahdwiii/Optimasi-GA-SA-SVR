@echo off
rem Klik dua kali file ini untuk membuka notebook di browser. Pemasangan hanya terjadi pada pemakaian pertama.
rem Paket Python dipasang di luar folder ini supaya folder tetap bersih saat diunggah ke GitHub.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\.venv-tuning-svr"
if not exist "%VENV%\Scripts\python.exe" (
    echo Menyiapkan untuk pertama kali. Butuh internet dan beberapa menit.
    python -m venv "%VENV%" || goto gagal
)
"%VENV%\Scripts\python.exe" -c "import streamlit, plotly, sklearn, openpyxl, jupyterlab, kaleido" 2>nul && goto buka
"%VENV%\Scripts\python.exe" -m pip install -r requirements-notebook.txt || goto gagal
"%VENV%\Scripts\python.exe" -m jupyterlab.labextensions disable "@jupyterlab/apputils-extension:announcements" >nul 2>nul
:buka
echo Notebook sedang dibuka di browser.
echo Jangan tutup jendela ini selama notebook dan aplikasi dipakai.
"%VENV%\Scripts\python.exe" -m jupyterlab Tuning_SVR_GA_SA.ipynb --ServerApp.use_redirect_file=False --FileCheckpoints.checkpoint_dir="%VENV%\checkpoints" --AsyncFileCheckpoints.checkpoint_dir="%VENV%\checkpoints" --log-level=ERROR
goto :eof
:gagal
echo.
echo Pemasangan gagal. Pastikan Python 3.12 atau lebih baru sudah terpasang dan komputer terhubung ke internet.
pause
