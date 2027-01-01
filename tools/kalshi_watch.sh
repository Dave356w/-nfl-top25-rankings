#!/usr/bin/env bash
# Keep the spread pricing page's Kalshi prices fresh from main (kalshi_refresh.yml).
#   kalshi_watch.sh once    refresh now and stop
#   kalshi_watch.sh watch   refresh through the day's kickoffs, handing over to
#                           a new run before GitHub's 6 hour limit
# A function, because each refresh resets this file to main while it runs.
set -euo pipefail

LIMIT=${WATCH_LIMIT:-19800}     # seconds before handing over
RETRY=${WATCH_RETRY:-300}       # after a refresh that published nothing

to_main() { git fetch -q --depth=1 origin main && git reset -q --hard FETCH_HEAD; }

# If another publisher lands first, start again from its data rather than merge
# two versions of the page. Returns 1 if there was nothing to publish, 2 if it
# could not be pushed.
publish() {
  local attempt
  for attempt in 1 2 3; do
    to_main || return 1
    python run_kalshi.py || return 1
    git add site/data/ats
    if git diff --cached --quiet; then echo "Nothing to publish."; return 1; fi
    git commit -q -m "data: Kalshi prices $(date -u +%Y-%m-%dT%H:%MZ)" || return 1
    if git push -q origin HEAD:main; then
      gh workflow run daily.yml --ref main -f pages_only=true ||
        echo "::warning::Prices are saved but the page was not republished"
      return 0
    fi
    echo "push attempt $attempt failed; starting again from main"
    sleep $((attempt * 5))
  done
  echo "::warning::Could not push the Kalshi prices after 3 attempts"
  return 2
}

watch() {
  local pause code left
  while true; do
    to_main || echo "::warning::Could not read main; using the last copy"
    code=0
    pause=$(python run_kalshi.py --wait) || code=$?
    if [ "$code" = 3 ]; then echo "No kickoff left to cover."; return 0; fi
    if [ "$code" != 0 ]; then return "$code"; fi
    if [ "$pause" = 0 ]; then
      publish && continue
      pause=$RETRY
    fi
    left=$((LIMIT - SECONDS))
    if [ "$left" -le 0 ]; then
      echo "Handing over to a new run."
      gh workflow run kalshi_refresh.yml --ref main -f watch=true
      return 0
    fi
    if [ "$pause" -gt "$left" ]; then pause=$left; fi
    echo "Next look in $((pause / 60)) min."
    sleep "$pause"
  done
}

main() {
  git config user.name "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  case "${1:-}" in
    once) publish || [ $? = 1 ] ;;
    watch) watch ;;
    *) echo "usage: $0 once|watch" >&2; return 2 ;;
  esac
}

main "$@"; exit
