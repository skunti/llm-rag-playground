#!/usr/bin/env bash
set -euo pipefail
API=${API:-http://127.0.0.1:8000/query}
Q=${1:-"What is the late payment fee for a personal loan under $10,000?"}
TOPK=${TOPK:-4}
MAXLEN=${MAXLEN:-150}
payload=$(jq -n --arg q "$Q" --argjson k $TOPK --argjson m $MAXLEN '{query:$q, top_k:$k, max_length:$m}')
curl -s -X POST "$API" -H "Content-Type: application/json" -d "$payload" | jq
