#!/bin/bash
# shared_detail_ml.py's picture as PDF (letters as shapes: Latin Modern would go in as Type 3 fonts, which ICML refuses) and PNG.   bash render_ml.sh WORK_FOLDER
set -euo pipefail
cd "$(dirname "$0")"; S=${1:?work folder}; H=$(grep -oE '^W, H = [0-9]+, [0-9]+' shared_detail_ml.py | grep -oE '[0-9]+$')
python3 shared_detail_ml.py
C=(google-chrome --headless --no-sandbox --disable-gpu)
(echo "<!doctype html><meta charset=\"utf-8\"><title>The shared detail network, technical version</title><style>@page{size:680px ${H}px;margin:0}body{margin:0}svg{display:block}</style>"; cat ml.svg) > "$S/page_ml.html"
"${C[@]}" --no-pdf-header-footer --print-to-pdf="$S/ml_fonts.pdf" "file://$S/page_ml.html" 2> /dev/null
gs -q -o shared-detail-network-technical.pdf -sDEVICE=pdfwrite -dNoOutputFonts -dCompatibilityLevel=1.5 "$S/ml_fonts.pdf"
"${C[@]}" --hide-scrollbars --force-device-scale-factor=3 --window-size=680,$H --screenshot="$PWD/shared-detail-network-technical.png" "file://$PWD/ml.svg" 2> /dev/null
for v in ml ml_dark; do "${C[@]}" --hide-scrollbars --force-device-scale-factor=2 --window-size=680,$H --screenshot="$S/$v.png" "file://$PWD/$v.svg" 2> /dev/null; done
pdftoppm -r 144 -png "$S/ml_fonts.pdf" "$S/fonts"; pdftoppm -r 144 -png shared-detail-network-technical.pdf "$S/outl"
pdfinfo shared-detail-network-technical.pdf | grep -E "Pages|Page size"; echo "fonts left in the PDF: $(pdffonts shared-detail-network-technical.pdf | tail -n +3 | wc -l)"
wc -c ml_widget.svg; ls -la shared-detail-network-technical.*
