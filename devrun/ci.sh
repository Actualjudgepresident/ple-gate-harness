#!/usr/bin/env bash
# Steps of .github/workflows/dev-runs.yml: plan | setup [docker] | build | run | collect
# Prints no task content: the evaluator's own output goes into the encrypted result.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; W="${PLE_WORK_DIR:-$RUNNER_TEMP/ple}"; KIT="$W/kit"; ENTRY="$W/entry"
NAME="${ARM}__${MODEL}__1"; export PATH="$HOME/.local/bin:$PATH" PLE_DEV_SET="$W/kit/eval/dev_set.yaml"; mkdir -p "$W/out"
API="${GEMINI_BASE:-https://generativelanguage.googleapis.com/v1beta/openai}"

plan() {
  local bad=0 m code
  for m in GEMINI_API_KEY HF_TOKEN RESULT_KEY; do [ -n "${!m:-}" ] || { echo "FAIL  the secret $m is not set"; bad=1; }; done
  [ $bad = 0 ] || exit 1
  for m in "$MODEL" "$JUDGE_MODEL"; do
    code="$(curl -s -o "$W/reply.json" -w '%{http_code}' "$API/chat/completions" -H "Authorization: Bearer $GEMINI_API_KEY" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$m\",\"max_completion_tokens\":500,\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK.\"}]}")"
    [ "$code" = 200 ] && echo "ok    $m" || { echo "FAIL  $m (HTTP $code, $(grep -oE '"status": *"[A-Z_]+"' "$W/reply.json" | head -1))"; bad=1; }
  done
  code="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/datasets/google/physical-engineerings-last-exam/auth-check)"
  [ "$code" = 200 ] && echo "ok    dataset access" || { echo "FAIL  dataset access (HTTP $code): accept the terms on its Hugging Face page"; bad=1; }
  [ $bad = 0 ] || exit 1
  PLE_DEV_SET="$W/dev_set.yaml"; curl -sfL "https://raw.githubusercontent.com/google-research/ple/$KIT_COMMIT/eval/dev_set.yaml" -o "$PLE_DEV_SET"
  echo "tasks=$(python3 "$HERE/runs.py" select . "$TASKS")" >> "$GITHUB_OUTPUT"
}

setup() {
  # the task images need more room than a runner starts with; these tool caches are not used here
  if [ "${1:-}" = docker ]; then sudo rm -rf /usr/local/lib/android /usr/share/dotnet /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache/CodeQL; df -h / | tail -1; fi
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; echo "$HOME/.local/bin" >> "$GITHUB_PATH"
  git clone -q https://github.com/google-research/ple.git "$KIT"; git -C "$KIT" checkout -q "$KIT_COMMIT"
  (cd "$KIT" && uv sync -q); [ "${1:-}" != docker ] || uv tool install -q harbor==0.20.0 --with websockets
}

entry() {  # the harness of this commit, set to this arm and model
  rm -rf "$ENTRY"; mkdir -p "$ENTRY"; (cd "$HERE/.." && git archive HEAD) | tar -x -C "$ENTRY"; rm -rf "$ENTRY/artifacts"
  sed -i "s|^model_api:.*|model_api: gemini/$MODEL|; s|HARNESS_ARM:.*|HARNESS_ARM: \"$ARM\"|" "$ENTRY/submission.yaml"
  case "$MODEL" in gemini-3*|gemma*) sed -i 's|REASONING_EFFORT:.*|REASONING_EFFORT: "high"|' "$ENTRY/submission.yaml";; esac
  echo "  TASK_MINUTES: \"$TASK_MINUTES\"" >> "$ENTRY/submission.yaml"
  git -C "$ENTRY" init -q; git -C "$ENTRY" add -A; git -C "$ENTRY" -c user.name=ple -c user.email=ple@localhost commit -qm "$ARM on $MODEL"
}

build() {  # needs no key: validates the submitted manifest and builds its container
  nproc; free -g | sed -n 2p; df -h / | tail -1; docker version --format '{{.Server.Version}}'
  entry; (cd "$KIT" && uv run python -m kit validate "$HERE/.." && uv run python -m kit build "$ENTRY")
}

seal() { (cd "$W" && tar -czf - "$@") | openssl enc -aes-256-cbc -pbkdf2 -iter 600000 -salt -pass env:RESULT_KEY > "$W/result.enc"; }
open_() { openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -pass env:RESULT_KEY < "$1" | tar -xz -C "$W"; }

run() {
  entry; local dir="$NAME.${GITHUB_RUN_ID}-$TASK"
  (umask 077; printf 'GEMINI_API_KEY=%s\nHF_TOKEN=%s\nJUDGE_MODEL=%s\n' "$GEMINI_API_KEY" "$HF_TOKEN" "$JUDGE_MODEL" > "$W/local.env")
  (cd "$KIT" && uv run python eval/run.py "$ENTRY" --env-file "$W/local.env" --tasks "$TASK" --trials 1 --no-export --out "$W/out/$dir") > "$W/out/$dir.console.log" 2>&1 || true
  rm -f "$W/local.env"
  # everything the run wrote except the task's own large inputs; the keys are never written there, and this checks
  if grep -rqF -e "$GEMINI_API_KEY" -e "$HF_TOKEN" "$W/out"; then echo "A key was found in the results, so they are not uploaded."; exit 1; fi
  (cd "$W" && find out -type f -size -40M) > "$W/files.txt"; seal -T "$W/files.txt"
  python3 "$HERE/runs.py" brief "$W/out/$dir"
}

collect() {
  entry; local id f d; mkdir -p "$W/dl" "$W/final"
  for id in $RUN_IDS; do gh run download "$id" -R "$GITHUB_REPOSITORY" -p 'r-*' -D "$W/dl/$id"; done
  while IFS= read -r f; do open_ "$f"; done < <(find "$W/dl" -name result.enc | sort)
  python3 "$HERE/runs.py" merge "$W/out" "$W/final"
  while IFS= read -r d; do   # the first measured run of each task, as in the merged scores
    (cd "$KIT" && uv run python -m kit artifacts "$ENTRY" --from "$d") >> "$W/final/artifacts.log" 2>&1 || echo "note: artifacts of ${d##*/} need a look (artifacts.log)"
  done < <(python3 "$HERE/runs.py" chosen "$W/out" "$NAME" | tr -d '\r')
  [ ! -d "$ENTRY/artifacts" ] || cp -R "$ENTRY/artifacts" "$W/final/"
  seal final out
}

"$@"
