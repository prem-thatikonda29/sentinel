#!/usr/bin/env bash
# Download the fine-tuned DistilBERT detector (about 250 MB) from the GitHub release.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
URL="https://github.com/prem-thatikonda29/sentinel/releases/download/v1.0.0/distilbert_v2.zip"
SHA="d95c0fa6698a95442324de8944a6bea7a76db089c79a6353d8f0cc928f478c6f"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fL --progress-bar -o "$TMP/model.zip" "$URL"
echo "$SHA  $TMP/model.zip" | shasum -a 256 -c - >/dev/null || { echo "Checksum mismatch"; exit 1; }
unzip -qo "$TMP/model.zip" -d "$ROOT/gateway/models"
echo "Installed in gateway/models/distilbert_v2. Use it with DETECTOR=distilbert."
