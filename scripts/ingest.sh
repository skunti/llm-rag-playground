#!/usr/bin/env bash
set -euo pipefail
API=${API:-http://127.0.0.1:8000/ingest}
shopt -s nullglob
files=(data/*.txt data/*.md data/*.docx)
if [ ${#files[@]} -eq 0 ]; then
  echo "No files in ./data (txt/md/docx). Add some first." >&2
  exit 1
fi
curl -s -X POST "$API" -H "accept: application/json" -H "Content-Type: multipart/form-data" $(for f in "${files[@]}"; do printf ' -F files=@%q' "$f"; done) | jq
