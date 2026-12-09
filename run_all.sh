#!/usr/bin/env bash
# One click: install, preflight on a small subset of the real data (catches problems in minutes),
# then the full reproduction. Interrupted runs resume where they stopped when this script is started again.
set -e
cd "$(dirname "$0")"

# ASSIST2017 and Junyi have no official direct-download link (account / sign-up pages). The official original files,
# official files exist on Hugging Face. Using them is your decision, so it is asked once here.
if [ -z "${GRACE_ALLOW_HF:-}" ] && [ -t 0 ]; then
  cat <<'TXT'
------------------------------------------------------------------------------------------
ASSIST2017 and Junyi are not offered as direct downloads by their owners
(ASSISTments sign-up page / PSLC DataShop account). The official original files
(checked by SHA-256) can be downloaded from Hugging Face:
  ASSIST2017: huggingface.co/datasets/Lucy9999/assist2017   (research use; cite the ASSISTments data)
  Junyi 2015: huggingface.co/datasets/Lucy9999/junyi2015    (non-commercial use only; cite
              Chang, Hsu & Chen, EDM 2015)
Answer y to download them from Hugging Face and accept those terms; answer N to place the files yourself
(run_all.py then prints the official instructions).
------------------------------------------------------------------------------------------
TXT
  read -r -p "Download the official ASSIST2017 and Junyi files from Hugging Face? [y/N] " ans
  case "$ans" in [yY]*) export GRACE_ALLOW_HF=1 ;; *) export GRACE_ALLOW_HF=0 ;; esac
fi

bash install.sh
python run_all.py --preflight "$@"
python run_all.py "$@"
