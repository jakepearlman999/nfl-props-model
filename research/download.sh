#!/usr/bin/env bash
# Download the nflverse files the research scripts use into research/raw/
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p raw; cd raw
B=https://github.com/nflverse/nflverse-data/releases/download
for y in 2021 2022 2023 2024 2025 2026; do
  curl -sL -o stats_player_week_$y.parquet "$B/stats_player/stats_player_week_$y.parquet"
  curl -sL -o snap_counts_$y.parquet "$B/snap_counts/snap_counts_$y.parquet"
done
curl -sL -o players.parquet "$B/players/players.parquet"
curl -sL -o games.csv https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv
