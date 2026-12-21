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

**Update**
```bash
cd ~/briefly && git pull && docker compose up -d --build
```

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
git log --oneline -5
git checkout <good-sha> && docker compose up -d --build
# back to the latest: git checkout main && docker compose up -d --build
```
If a bad version damaged the data, stop the bot, restore the tarball or the `.backup` file into `data/`, `chown -R 1000:1000 data`, then start it.

**Stop**: `docker compose down` (the data stays in `./data`).

## Design notes

- **Long polling, not a webhook.** The bot calls Telegram's `getUpdates`, so it needs no domain, no TLS certificate and no inbound port: a VM with SSH alone is enough. The cost is one open HTTP request at a time and a slightly higher latency, which doesn't matter at this scale. A webhook would pay off only with many replicas behind a load balancer.
- **One container, one process.** python-telegram-bot's JobQueue runs ingestion, indexing and the digest tick inside the bot process. That means no cron, no worker and no broker. The pipeline is light (a few Gemini calls a day, embeddings on CPU).
- **Embedded Qdrant requires a single process.** Local mode locks `data/qdrant_storage`, so only one process may open it. That rules out scaling to replicas or running a separate indexer container. Moving to a Qdrant server container would be the next step if that were needed.
- **State on a bind-mounted volume.** `./data` holds SQLite, Qdrant and the 64 MB FastEmbed model cache. The image stays stateless and rebuildable, the data survives rebuilds, and a backup is a copy of one folder. The container runs as uid 1000, not root.
- **Secrets through `env_file`.** `.env` is excluded from the image by `.dockerignore`. `load_dotenv` doesn't override variables already set, so the environment Compose injects wins.
- **Reproducible builds.** `requirements.lock` pins every package resolved in the dev environment, and it is installed in its own layer before the code is copied, so code changes rebuild in seconds.
- **Log retention.** `/privacy` promises that logs are deleted after 14 days. The `local` driver keeps at most 3 × 10 MB, and logs vanish when the container is recreated. At our volume that drops lines well before 14 days, but it is a size cap. For a strict age limit, switch to the `journald` driver with `MaxRetentionSec=14day` (see the comment in `docker-compose.yml`).
- **`init: true` and a 30 s grace period.** tini forwards SIGTERM to Python, which lets PTB stop polling and the scheduler cleanly before Docker sends SIGKILL.
