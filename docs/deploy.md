# Deploying Briefly

Briefly is one long-running process (`python -m briefly.bot`) in one Docker container. It uses long polling, so the server needs **no public URL, no open port and no TLS**: only outbound HTTPS and a persistent disk for `data/`.

Target: a free Ubuntu 24.04 VM. The first choice is **Oracle Cloud Ampere A1** (ARM64, Always Free). The fallback is a **GCP e2-micro** (x86, 1 GB RAM, Always Free in some US regions).

## 1. Create the VM

**Oracle Cloud (A1 Flex, ARM64)**
- Compute → Instances → Create. Image: *Canonical Ubuntu 24.04* (aarch64). Shape: *VM.Standard.A1.Flex*, 1–2 OCPU and 6–12 GB RAM (the Always Free limit is 4 OCPU / 24 GB in total).
- Add your SSH public key. The default user is `ubuntu`.
- "Out of capacity" is common: try another availability domain, or retry later. Upgrading to Pay As You Go (still free inside the limits) makes it much easier to get an A1.
- No ingress rules are needed beyond SSH (22), which is open by default.

**GCP e2-micro (fallback)**
- Compute Engine → VM instance, region `us-west1`, `us-central1` or `us-east1` (the free-tier regions), machine type `e2-micro`, boot disk Ubuntu 24.04 LTS (x86/64), *standard persistent disk* of 30 GB.
- 1 GB of RAM is tight: the swap file in step 3 is **required**.

## 2. SSH in

```bash
ssh ubuntu@<IP>          # Oracle; on GCP: gcloud compute ssh <vm-name>, or your user@IP
```

## 3. Add a 2 GB swap file (needed on 1 GB hosts, harmless elsewhere)

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

## 4. Install Docker Engine and the compose plugin (Docker's apt repo)

```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl git sqlite3
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER && sudo systemctl enable --now docker
exit   # log out and back in so the docker group applies
```

## 5. Get the code

```bash
git clone https://github.com/hadiyahya11/briefly.git ~/briefly
```

## 6. Copy the secrets and the data from the laptop

**Stop the local bot first.** Telegram allows one long-poller per token. A second one gets `Conflict: terminated by other getUpdates request`, and both would run the scheduled jobs.

On the laptop, from the project root:

```bash
rsync -az --info=progress2 data/ ubuntu@<IP>:~/briefly/data/   # ~90 MB: SQLite, Qdrant, model cache
scp .env ubuntu@<IP>:~/briefly/.env
```

On the VM:

```bash
cd ~/briefly
chmod 600 .env
sudo chown -R 1000:1000 data     # the container runs as uid 1000
```

The SQLite copy is consistent only if the local bot was stopped before the rsync.

## 7. Start it

```bash
docker compose up -d --build     # the first build takes a few minutes (on A1, it is also the arm64 test)
docker compose logs -f           # expect the bot to start, then scheduled ingest/digest logs
docker compose ps
```

Check in Telegram: send `/start`, then `/stats` from an admin chat.

## Operations

**Update**: pushes to `main` deploy automatically (see *Auto-deploy* below). By hand, on the VM:
```bash
~/briefly/scripts/deploy.sh      # fetch main, rebuild, restart, wait until the bot is ready
```
The script runs `git fetch` + `git reset --hard origin/main`, `docker compose build` and `docker compose up -d --remove-orphans`. If the container was recreated, it waits up to 180 s for the `bot ready:` log line, then 30 s more, and checks that the container is still running with no restart. Otherwise it prints the last 50 log lines and exits 1. If nothing changed, it says `image and config unchanged, bot not restarted`.

- `git reset --hard` keeps untracked files (`.env`, `data/`) but **discards hand edits to tracked files** on the VM. Change them in git instead.
- A change to `deploy.sh` itself takes effect from the next deploy (bash has already read the old version).
- `deploy.sh` must keep its executable bit in git (`git update-index --chmod=+x scripts/deploy.sh`), or the forced command fails.
- Only dangling images are pruned. If the disk gets tight, run `docker builder prune` now and then to drop the build cache.

**Logs**: `docker compose logs --since 1h bot` (rotated: 3 × 10 MB, see below).

**Memory**
```bash
docker stats --no-stream         # container RSS
free -h                          # host RAM and swap use
```

**Backup** (from the VM. An online SQLite backup is safe while the bot runs; Qdrant can be rebuilt with `python -m briefly.index`, but copying it with the bot stopped is simpler)
```bash
sqlite3 data/briefly.sqlite ".backup data/briefly-$(date +%F).sqlite"
# full copy, consistent:
docker compose stop && tar czf ~/briefly-data-$(date +%F).tgz data && docker compose start
# pull to the laptop:
rsync -az ubuntu@<IP>:~/briefly-data-*.tgz backups/
```

**Rollback**
```bash
cd ~/briefly && git log --oneline -5
scripts/deploy.sh <good-sha>     # back to the latest: scripts/deploy.sh
```
Or from GitHub: Actions → *tests* → *Run workflow* with the sha. The next push to `main` deploys the latest again. The script refuses a commit older than `scripts/deploy.sh` itself (it would break auto-deploy); for those, use `git checkout <sha> && docker compose up -d --build`.
If a bad version damaged the data, stop the bot, restore the tarball or the `.backup` file into `data/`, `chown -R 1000:1000 data`, then start it.

**Stop**: `docker compose down` (the data stays in `./data`).

### Auto-deploy (GitHub Actions)

**How it works.** Every push to `main` runs the `tests` workflow. When `pytest` passes, the `deploy` job SSHes to the VM with a deploy key. On the VM, that key can only run one command, `scripts/deploy.sh`, which updates the repo to the commit that was tested (it must be on `main`), rebuilds the image and waits until the bot is ready and stays up for 30 s. The job fails if the bot doesn't come up, so a red run in the Actions tab means "look at the logs". Deploys run one at a time (a newer push waits for the running one), with a 30 min timeout: a `requirements.lock` change rebuilds the dependencies, which takes 10+ min on the 1 GB VM.

**Only image changes restart the bot.** A push that changes the image (`src/`, `pyproject.toml`, `requirements.lock`, the `Dockerfile`) recreates the container. A change to `docker-compose.yml` alone does too, because `up -d` recreates a container whose config changed. A push that only changes docs or tests leaves the bot running. A restart runs the start-up ingest, so a burst of code pushes means a burst of ingests (cheap: no LLM calls). Telegram updates sent during the restart are picked up when polling resumes.

**One-time setup**

1. On the laptop, create a key used only for deploys:
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/briefly_deploy -N "" -C briefly-deploy
   ```
2. On the VM, add the public key (`~/.ssh/briefly_deploy.pub`) to `~/.ssh/authorized_keys` as one line, with a forced command:
   ```
   command="/home/hadiyahya/briefly/scripts/deploy.sh",restrict ssh-ed25519 AAAA... briefly-deploy
   ```
3. On the laptop, record the VM's host key, so the runner can check it is talking to the real VM:
   ```bash
   ssh-keyscan -t ed25519 <IP>      # the output line is DEPLOY_KNOWN_HOSTS
   ssh-keygen -lF <IP>              # the fingerprint your laptop already trusts
   ssh-keyscan -t ed25519 <IP> | ssh-keygen -lf -   # must show the same fingerprint
   ```
   A scan can be intercepted; comparing it with the key you have been using for weeks makes sure it isn't.
4. Add four repository secrets, with `gh secret set` or in Settings → Secrets and variables → Actions:
   ```bash
   gh secret set DEPLOY_SSH_KEY < ~/.ssh/briefly_deploy
   ssh-keyscan -t ed25519 <IP> | gh secret set DEPLOY_KNOWN_HOSTS
   gh secret set DEPLOY_HOST --body "<IP>"
   gh secret set DEPLOY_USER --body "hadiyahya"
   ```
5. Test it: Actions → *tests* → *Run workflow* (empty sha). The deploy job should end with `deployed <sha>`.

**Rollback**: Actions → *tests* → *Run workflow* with the commit sha, or `scripts/deploy.sh <sha>` on the VM (see *Rollback* above).

**Why a forced command.** The private key lives in GitHub's secrets, so assume it can leak. With `command="..."`, the VM ignores whatever command the client asks for and runs `scripts/deploy.sh`; `restrict` also turns off port forwarding, agent forwarding and the terminal. The client's command string only reaches the script as `SSH_ORIGINAL_COMMAND`, which it accepts only as a commit sha (7–40 hex characters) that is `main` or an ancestor of it. So a leaked key can redeploy `main` or an older commit of it, but it can't open a shell, read `.env` or touch `data/`. The workflow also passes the sha through an environment variable, never by pasting `${{ }}` into the script, so a crafted input can't inject shell code on the runner.

## Design notes

- **Long polling, not a webhook.** The bot calls Telegram's `getUpdates`, so it needs no domain, no TLS certificate and no inbound port: a VM with SSH alone is enough. The cost is one open HTTP request at a time and a slightly higher latency, which doesn't matter at this scale. A webhook would pay off only with many replicas behind a load balancer.
- **One container, one process.** python-telegram-bot's JobQueue runs ingestion, indexing and the digest tick inside the bot process. That means no cron, no worker and no broker. The pipeline is light (a few Gemini calls a day, embeddings on CPU).
- **Embedded Qdrant requires a single process.** Local mode locks `data/qdrant_storage`, so only one process may open it. That rules out scaling to replicas or running a separate indexer container. Moving to a Qdrant server container would be the next step if that were needed.
- **State on a bind-mounted volume.** `./data` holds SQLite, Qdrant and the 64 MB FastEmbed model cache. The image stays stateless and rebuildable, the data survives rebuilds, and a backup is a copy of one folder. The container runs as uid 1000, not root.
- **Secrets through `env_file`.** `.env` is excluded from the image by `.dockerignore`. `load_dotenv` doesn't override variables already set, so the environment Compose injects wins.
- **Reproducible builds.** `requirements.lock` pins every package resolved in the dev environment, and it is installed in its own layer before the code is copied, so code changes rebuild in seconds.
- **Log retention.** `/privacy` promises that logs are deleted after 14 days. The `local` driver keeps at most 3 × 10 MB, and logs vanish when the container is recreated. At our volume that drops lines well before 14 days, but it is a size cap. For a strict age limit, switch to the `journald` driver with `MaxRetentionSec=14day` (see the comment in `docker-compose.yml`).
- **`init: true` and a 30 s grace period.** tini forwards SIGTERM to Python, which lets PTB stop polling and the scheduler cleanly before Docker sends SIGKILL.
