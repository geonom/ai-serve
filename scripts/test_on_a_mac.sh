#!/usr/bin/env bash
# What only a Mac can test (docs/testing-on-a-mac.md): image analysis (ai-serve-vision) and ComfyUI (ai-serve-image)
# with a small model -- BiRefNet (cutting out, 0.4 GB); --with-klein adds FLUX.2 [klein] 4B (7.7 GB): a picture from
# text and an edit of the test portrait. A fresh copy in ~/ai-serve-test on its own port (8031, AI_SERVE_TEST_PORT=...
# for another): an existing ai-serve is not touched, and the test stops if a port it needs is taken -- the plugins'
# ports are fixed in their manifests, so stop a running ai-serve first (./ai-serve stop --all). Real cold-start times:
# put HF_HOME=$(mktemp -d) in front (else models already in ~/.cache/huggingface are reused).
# Everything goes to ~/ai-serve-mac-test.txt -- send that file back.
#
#   curl -fsSL https://raw.githubusercontent.com/geonom/ai-serve/main/scripts/test_on_a_mac.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/geonom/ai-serve/main/scripts/test_on_a_mac.sh | bash -s -- --with-klein
#
# Tidy up afterwards: rm -rf ~/ai-serve-test (the models are inside it).
set -uo pipefail
DIR="${AI_SERVE_TEST_DIR:-$HOME/ai-serve-test}"
PORT="${AI_SERVE_TEST_PORT:-8031}"
KLEIN=0
for a in "$@"; do [ "$a" = "--with-klein" ] && KLEIN=1; done
REPORT="$HOME/ai-serve-mac-test.txt"
: > "$REPORT"
say() { echo "$*" | tee -a "$REPORT"; }
run() { "$@" >> "$REPORT" 2>&1; }

say "== ai-serve Mac test, $(date '+%Y-%m-%d %H:%M')"
say "macOS $(sw_vers -productVersion 2>/dev/null), $(uname -m), $(sysctl -n machdep.cpu.brand_string 2>/dev/null)," \
    "$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB RAM, $(df -h "$HOME" | awk 'NR==2 {print $4}') free"
command -v uv >/dev/null || { say "uv is missing: curl -LsSf https://astral.sh/uv/install.sh | sh -- then run this again"; exit 1; }
for p in "$PORT" 8068 8188 8189 8192; do
    if lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then
        say "port $p is in use -- stop what listens there (another ai-serve?) and run this again"; exit 1
    fi
done

say "== 1. a fresh copy in $DIR"
if [ -d "$DIR/.git" ]; then run git -C "$DIR" pull -q; else run git clone -q https://github.com/geonom/ai-serve "$DIR"; fi
cd "$DIR" || exit 1
say "   $(git log --oneline -1)"
for p in plugins/ai-serve-vision plugins/ai-serve-image; do   # from an earlier run: brought up to date too
    [ -d "$p/.git" ] && { run git -C "$p" pull -q || say "   $p: git pull FAILED"; say "   $p: $(git -C "$p" log --oneline -1)"; }
done

say "== 2. install: the vision offer (ai-serve-vision), then ai-serve-image with BiRefNet$([ $KLEIN = 1 ] && echo ' and FLUX.2 [klein] 4B')"
t0=$(date +%s)
if ./install.sh --offers vision-faces --skip-llamacpp --yes >> "$REPORT" 2>&1; then say "   vision offer: ok"; else say "   vision offer: FAILED (see above)"; fi
{ grep -v '^AI_SERVE_PORT=' ai-serve.local.env 2>/dev/null; echo "AI_SERVE_PORT=$PORT"; } > ai-serve.local.env.tmp && mv ai-serve.local.env.tmp ai-serve.local.env
[ -d plugins/ai-serve-image ] || ./ai-serve plugin add https://github.com/geonom/ai-serve-image < /dev/null >> "$REPORT" 2>&1
MODELS=birefnet; [ $KLEIN = 1 ] && MODELS=birefnet,flux2-klein-4b
if (cd plugins/ai-serve-image && ./setup.sh --models "$MODELS") >> "$REPORT" 2>&1; then say "   ai-serve-image setup: ok"
else say "   ai-serve-image setup: FAILED (see above)"; fi
say "   install took $(( $(date +%s) - t0 )) s"

say "== 3. the gateway on port $PORT"
AI_SERVE_PORT=$PORT ./ai-serve start -d >> "$REPORT" 2>&1
for _ in $(seq 1 90); do curl -sf "localhost:$PORT/api/version" >/dev/null && break; sleep 2; done
curl -s "localhost:$PORT/api/version" | python3 -c "import json,sys; d=json.load(sys.stdin); print('   backend', d.get('version'), '|', d.get('os'), d.get('os_version'), '|', [g.get('name') for g in d.get('gpus', [])])" 2>&1 | tee -a "$REPORT"

FIX=plugins/ai-serve-vision/tests/fixtures
say "== 4. faces (ai-serve-vision)"
for f in group_bw portrait landscape; do
    t=$(date +%s)
    out=$(curl -s -m 600 "localhost:$PORT/v1/vision/analyze" -F "image=@$FIX/$f.jpg" -F tasks=faces)
    echo "$out" | python3 -c "import json,sys; d=json.load(sys.stdin); print('   $f.jpg:', len(d['images'][0]['faces']), 'face(s)', '| $(( $(date +%s) - t )) s')" 2>/dev/null \
        | tee -a "$REPORT" || say "   $f.jpg: FAILED -- ${out:0:300}"
done

say "== 5. cutting out with ComfyUI + BiRefNet (the first call starts ComfyUI, can take minutes)"
for i in 1 2; do
    t=$(date +%s)
    out=$(curl -s -m 1800 "localhost:$PORT/v1/images/edits" -F "image=@$FIX/portrait.jpg" -F task=remove_background)
    echo "$out" | python3 -c "import json,sys,base64; d=json.load(sys.stdin); b=base64.b64decode(d['data'][0]['b64_json']); open('$HOME/ai-serve-cutout.png','wb').write(b); print('   call $i: ok,', len(b)//1024, 'KB, ~/ai-serve-cutout.png | $(( $(date +%s) - t )) s')" 2>/dev/null \
        | tee -a "$REPORT" || say "   call $i: FAILED -- ${out:0:400}"
done

if [ $KLEIN = 1 ]; then
    say "== 6. FLUX.2 [klein] 4B: a picture from text, then an edit of the portrait"
    klein() {   # $1 label, $2 output file, rest: curl arguments
        local label=$1 file=$2; shift 2
        local t; t=$(date +%s)
        local out; out=$(curl -s -m 1800 "$@")
        echo "$out" | python3 -c "import json,sys,base64; d=json.load(sys.stdin); b=base64.b64decode(d['data'][0]['b64_json']); open('$HOME/$file','wb').write(b); print('   $label: ok,', len(b)//1024, 'KB, ~/$file | $(( $(date +%s) - t )) s')" 2>/dev/null \
            | tee -a "$REPORT" || say "   $label: FAILED -- ${out:0:400}"
    }
    for i in 1 2; do
        klein "from text $i" ai-serve-klein.png "localhost:$PORT/v1/images/generations" -H 'Content-Type: application/json' \
              -d '{"model": "flux2-klein-4b", "prompt": "a red bicycle leaning against a white wall, morning light", "aspect_ratio": "1:1"}'
    done
    klein "edit" ai-serve-klein-edit.png "localhost:$PORT/v1/images/edits" -F "image=@$FIX/portrait.jpg" \
          -F model=flux2-klein-4b -F "prompt=turn this photo into a pencil sketch" -F task=edit
fi

say "== 7. logs on failure"
if grep -q FAILED "$REPORT"; then
    for l in logs/backend.log plugins/ai-serve-image/logs/*.log plugins/ai-serve-vision/logs/*.log; do
        [ -f "$l" ] && { echo "--- $l (last 40 lines)" >> "$REPORT"; tail -40 "$l" >> "$REPORT"; }
    done
    say "   added the last log lines"
else
    say "   nothing failed"
fi
./ai-serve stop --all >> "$REPORT" 2>&1
say "== done -- please send $REPORT (and look at ~/ai-serve-cutout.png). Tidy up: rm -rf $DIR"
