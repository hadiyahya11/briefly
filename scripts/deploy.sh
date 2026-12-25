#!/usr/bin/env bash
# Deploy Briefly on the VM: update the repo to origin/main (or a given commit of
# main), rebuild the image, restart the compose service if anything changed,
# then wait until the bot is ready and stays up.
#
#   scripts/deploy.sh            # deploy the latest main
#   scripts/deploy.sh <sha>      # deploy a commit of main (rollback, or the exact tested commit)
#
# Also the forced command of the GitHub Actions deploy key (docs/deploy.md):
# then the optional sha arrives in SSH_ORIGINAL_COMMAND.
#
# Everything is inside main(), called on the last line: `git reset` rewrites
# this very file, and bash reads scripts lazily, so without the function it
# could run a mix of the old and new versions. `exit` right after main keeps
# bash from reading anything past that line. A change to this file therefore
# takes effect from the next deploy.
set -euo pipefail

SHA_RE='^[0-9a-f]{7,40}$'
READY_LINE='bot ready:'   # logged at the end of post_init (src/briefly/bot/app.py)
HEALTH_TIMEOUT=180        # seconds to wait for READY_LINE
STABLE_SECONDS=30         # then the container must still be up, with no restart
LOCK_FILE=/tmp/briefly-deploy.lock

log() { printf '%s\n' "$*"; }
die() { printf 'deploy: %s\n' "$*" >&2; exit 1; }

main() {
    # one deploy at a time, also against a manual run on the VM
    if command -v flock >/dev/null; then
        exec 9>"$LOCK_FILE"
        flock -n 9 || die "another deploy is running"
    fi

    local target="${1:-${SSH_ORIGINAL_COMMAND:-}}"
    # trim the whitespace an SSH command string may carry
    target="${target#"${target%%[![:space:]]*}"}"
    target="${target%"${target##*[![:space:]]}"}"
    if [[ -n "$target" && ! "$target" =~ $SHA_RE ]]; then
        die "not a commit sha: '$target' (expected 7-40 lowercase hex characters)"
    fi

    cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."

    local old new
    old="$(git rev-parse --short HEAD)"
    git fetch --quiet origin main
    if [[ -n "$target" ]]; then
        new="$(git rev-parse --verify --quiet "${target}^{commit}")" \
            || die "commit $target not found after fetching origin/main"
        git merge-base --is-ancestor "$new" origin/main \
            || die "commit $target is not on main"
        # rolling back past this script would break the deploy key's forced command
        git cat-file -e "${new}:scripts/deploy.sh" 2>/dev/null \
            || die "commit $target has no scripts/deploy.sh; roll back by hand (docs/deploy.md)"
    else
        new="$(git rev-parse origin/main)"
    fi
    # --hard keeps untracked files (.env, data/: no git clean), but discards
    # hand edits to tracked files
    git reset --quiet --hard "$new"
    new="$(git rev-parse --short HEAD)"
    log "repo: $old -> $new"

    # Build first, while the old container keeps serving.
    docker compose --progress plain build bot

    local old_cid old_state new_cid since
    old_cid="$(container_id)"
    old_state="$(container_state "$old_cid")"
    since="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    # recreates the container only if the image or the compose config changed
    docker compose up -d --remove-orphans
    new_cid="$(container_id)"

    if [[ -n "$old_cid" && "$new_cid" == "$old_cid" && "$old_state" == "running" ]]; then
        log "image and config unchanged, bot not restarted"
    else
        wait_ready "$since" || fail "the bot did not log '$READY_LINE' within ${HEALTH_TIMEOUT}s"
        sleep "$STABLE_SECONDS"
        local cid state
        cid="$(container_id)"
        state="$(docker inspect -f '{{.State.Status}} {{.RestartCount}}' "$cid" 2>/dev/null || true)"
        [[ "$cid" == "$new_cid" && "$state" == "running 0" ]] \
            || fail "the bot did not stay up for ${STABLE_SECONDS}s (state: ${state:-none})"
        log "bot stable for ${STABLE_SECONDS}s"
    fi

    docker image prune -f >/dev/null   # dangling images only (the previous build)
    log "deployed $new"
}

container_id() { docker compose ps -q bot 2>/dev/null || true; }

container_state() {
    [[ -n "$1" ]] || return 0
    docker inspect -f '{{.State.Status}}' "$1" 2>/dev/null || true
}

fail() {
    log "deploy: $1; last 50 log lines:"
    docker compose logs --no-color --tail 50 bot || true
    exit 1
}

# Ready = the container is running (not restarting) and has logged READY_LINE
# since the deploy started. The logs are captured first: piping into `grep -q`
# under pipefail can fail with SIGPIPE when grep exits early.
wait_ready() {
    local since="$1" deadline=$((SECONDS + HEALTH_TIMEOUT)) cid state logs
    while ((SECONDS < deadline)); do
        cid="$(container_id)"
        if [[ -n "$cid" ]]; then
            state="$(docker inspect -f '{{.State.Status}} {{.State.Restarting}}' "$cid" 2>/dev/null || true)"
            if [[ "$state" == "running false" ]]; then
                logs="$(docker compose logs --no-color --since "$since" bot 2>/dev/null || true)"
                if [[ "$logs" == *"$READY_LINE"* ]]; then
                    log "bot ready (container ${cid:0:12})"
                    return 0
                fi
            fi
        fi
        sleep 5
    done
    return 1
}

main "$@"; exit
