@echo off
REM One click: install, preflight on a small subset of the real data, then the full reproduction.
cd /d %~dp0
setlocal
set "ANS="
if not defined GRACE_ALLOW_HF (
  echo ------------------------------------------------------------------------------------------
  echo ASSIST2017 and Junyi are not offered as direct downloads by their owners. The official
  echo original files, checked by SHA-256, can be downloaded from Hugging Face:
  echo   ASSIST2017: huggingface.co/datasets/Lucy9999/assist2017  - research use, cite ASSISTments
  echo   Junyi 2015: huggingface.co/datasets/Lucy9999/junyi2015   - non-commercial use only, cite
  echo               Chang, Hsu and Chen, EDM 2015
  echo Answer y to download them from Hugging Face and accept those terms; N to place the files yourself.
  echo ------------------------------------------------------------------------------------------
  set /p ANS="Download the official ASSIST2017 and Junyi files from Hugging Face? [y/N] "
)
if /i "%ANS%"=="y" set GRACE_ALLOW_HF=1
if /i "%ANS%"=="yes" set GRACE_ALLOW_HF=1
python -m pip install -r requirements.txt
python -m grace.doctor
python run_all.py --preflight %*
if errorlevel 1 goto end
python run_all.py %*
:end
pause
