#!/usr/bin/env bash
# Mac side: stage the committed window kit to the head as nvidia, into a fresh folder per commit.
# Ships exactly the bytes of one resolved commit (git archive), plus the pinned tokenizer (not in
# Git). A staged folder is never overwritten, so a running controller can never be edited in place.
set -euo pipefail
ROOT="$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
HEAD_HOST=${HEAD_HOST:-nvidia@spark-a183.local}
COMMIT=$(git -C "$ROOT" rev-parse --verify 'HEAD^{commit}')
[[ -z $(git -C "$ROOT" status --porcelain --untracked-files=all -- windows/lil-gb10) ]] \
    || { echo "windows/lil-gb10 has uncommitted or untracked files; commit first" >&2; exit 1; }
CONF=$(git -C "$ROOT" show "$COMMIT:windows/lil-gb10/window.conf")
R=$(sed -n 's/^R=//p' <<<"$CONF")
WANT=$(sed -n 's/^TOKENIZER_SHA256=//p' <<<"$CONF")
[[ $R == /home/nvidia/* && ${#WANT} == 64 ]] || { echo "window.conf at $COMMIT lacks R or the tokenizer digest" >&2; exit 1; }
TOKENIZER=${TOKENIZER:-${DSV41_INPUTS:-$ROOT/../inputs-isolated}/base-meta/tokenizer.json}
[[ $(shasum -a 256 "$TOKENIZER" | cut -d' ' -f1) == "$WANT" ]] || { echo "tokenizer digest" >&2; exit 1; }
DEST="$R/kit/${COMMIT:0:12}"
SSH=(ssh -o BatchMode=yes "$HEAD_HOST")
TMP=$("${SSH[@]}" "set -e; mkdir -p '$R/kit'; test ! -e '$DEST' || { echo 'already staged: $DEST' >&2; exit 3; }; mktemp -d '$R/kit/.stage.XXXXXX'")
git -C "$ROOT" archive "$COMMIT" windows/lil-gb10 | "${SSH[@]}" "tar -x -C '$TMP' --strip-components=2"
scp -q -o BatchMode=yes "$TOKENIZER" "$HEAD_HOST:$TMP/tokenizer.json"
"${SSH[@]}" "set -e; cd '$TMP'; echo '$WANT  tokenizer.json' | sha256sum -c --quiet -
    for f in window.sh window.conf memwatch.py memwatch_report.py release_cache.py smoke.py bench.py sessions.py ladder.py spec_metrics.py; do test -s \"\$f\"; done
    echo '$COMMIT' > COMMIT; chmod 0755 '$TMP'; mv -T '$TMP' '$DEST'; echo 'staged $DEST'"
