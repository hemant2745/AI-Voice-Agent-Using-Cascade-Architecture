# College Vidya AI Voice Calling Platform — Deployment Guide

This guide explains how to verify the repository locally, push it safely to GitHub, deploy the **Next.js frontend** on **AWS Amplify Hosting**, and deploy the **FastAPI backend, Cascade voice worker, PostgreSQL, Redis, and Nginx** separately on an AWS Linux EC2 server (`ap-south-1` Mumbai).

> **Important Architecture Split**
> - **AWS Amplify** hosts only the Next.js frontend (`frontend/`).
> - **AWS EC2 (Docker Compose)** runs PostgreSQL, Redis, FastAPI + embedded Cascade campaign worker (`backend_api`), and Nginx (`443` HTTPS + WSS).
> - **Do not** attempt to run Python workers, PostgreSQL, or Redis inside AWS Amplify.

---

## 1. Repository Structure

```text
College-Vidya-Post-Admission-Agent/
├── amplify.yml                          # AWS Amplify monorepo build spec (appRoot: frontend)
├── Dockerfile                           # Python 3.12 backend + Cascade voice runtime image
├── .dockerignore                        # Excludes .env files, keys, venvs, frontend, logs
├── docker-compose.yml                   # Local dev Postgres + Redis containers
├── docker-compose.prod.yml              # Production/demo EC2 stack (API, worker, DB, Redis, Nginx)
├── .env.production.example              # Docker Compose env template (server-only copy to .env.production)
├── frontend/                            # Next.js 15 App Router UI (deployed to AWS Amplify)
│   ├── .env.example
│   ├── .env.production.example
│   └── src/
├── backend/                             # FastAPI control plane, migrations, workers
│   ├── .env.staging.example
│   ├── .env.production.example
│   ├── alembic.ini
│   └── app/workers/runner.py            # Graceful persistent ConcurrentCampaignWorker entrypoint
├── deploy/
│   ├── nginx.vobiz.staging.conf.example # Webhook/WSS-only staging Nginx template
│   └── nginx.vobiz.prod.conf.example    # Production Nginx template (REST API + Vobiz webhooks + WSS)
├── runtime/, services/, telephony/, ... # Python Cascade voice engine & Vobiz adapter
├── agents/, prompts/                    # Agent configs and system prompts
└── tests/, backend/tests/               # Automated offline test suites
```

---

## 2. Local Production Build Verification

Before pushing to GitHub, verify both the frontend build and backend offline tests locally (Windows PowerShell):

### Frontend check (`frontend/`)

```powershell
cd "<REPO_ROOT>\frontend"
npm.cmd ci
npm.cmd run typecheck
npm.cmd run lint
$env:NEXT_PUBLIC_API_BASE_URL="https://api.your-domain.com"
npm.cmd run build
Remove-Item Env:\NEXT_PUBLIC_API_BASE_URL
```

### Backend & voice worker offline checks

```powershell
cd "<REPO_ROOT>\backend"
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider

cd "<REPO_ROOT>"
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider tests\test_stage5_vobiz_telephony.py tests\test_stage5_step3_campaign_telephony_dispatch.py
```

---

## 3. GitHub Preparation (Secret-Safe)

1. Confirm `.gitignore` excludes `.env`, `.env.*`, `backend/.env`, `backend/.env.*`, `deploy/*.conf`, `*.pem`, `*.key`, `.venv/`, `node_modules/`, and `*.db*` (keeping `*.example` templates tracked).
2. If you see a Git "dubious ownership" warning on Windows, run once:
   ```powershell
   git config --global --add safe.directory "<REPO_ROOT>"
   ```
3. Check that **zero** `.env` files, keys, or SQLite DB files appear in `git status`:
   ```powershell
   cd "<REPO_ROOT>"
   git status
   ```
4. Commit and push to your private GitHub repository (`main` branch). Never force-push secrets or `.env` files.

---

## 4. Connecting GitHub to AWS Amplify (Frontend)

1. Open **AWS Console → AWS Amplify → Create new app**.
2. Choose **GitHub** and authorize access to your repository and branch (for example `main`).
3. When asked about monorepo configuration, confirm the app folder is **`frontend`**.
4. Verify Amplify detects root **`amplify.yml`** (`appRoot: frontend`, `baseDirectory: .next`).
5. Ensure the Amplify platform type is **Next.js – SSR (`WEB_COMPUTE`)**.
6. Wait to trigger or validate the first build until Step 5 environment variables are added.

---

## 5. Amplify Environment Variables and Build Configuration

In **AWS Amplify Console → Hosting → Environment variables**, add:

| Variable | Example Value | Required |
| :--- | :--- | :---: |
| `NEXT_PUBLIC_API_BASE_URL` | `https://api.your-domain.com` | **Yes** |
| `AMPLIFY_MONOREPO_APP_ROOT` | `frontend` | **Yes** |

Rules:
- `NEXT_PUBLIC_API_BASE_URL` **must** use `https://` and **must never** contain `localhost`, `127.0.0.1`, or a trailing `/`. Root `amplify.yml` fails the build if it is missing or points to localhost.
- Never place backend database URLs, Fernet keys, or Vobiz/Sarvam/Gemini API keys into Amplify environment variables.
- Reference template: `frontend/.env.production.example`.

---

## 6. Backend Deployment Requirements (AWS EC2 Mumbai `ap-south-1`)

Launch an Ubuntu 24.04 LTS EC2 instance in **`ap-south-1` (Mumbai)** (`t4g.small` or `t3.small`, 2 vCPU / 2 GiB RAM, 30 GB `gp3` EBS, 1 Elastic IP):

1. **EC2 Security Group (Firewall):**
   - Allow inbound TCP `443` (HTTPS + WSS) from `0.0.0.0/0` (or tighten `/api/v1/telephony/vobiz/*` at WAF/Nginx later).
   - Allow inbound TCP `80` temporarily/for ACME HTTP-01 TLS renewal and `301` redirect to HTTPS.
   - Allow inbound TCP `22` (SSH) **only** from your admin IP (`/32`).
   - **Never** expose ports `5432` (PostgreSQL), `6379` (Redis), or `8000` (raw Uvicorn) publicly.
2. **Install Docker Engine & Compose Plugin on Ubuntu:**
   ```bash
   sudo apt-get update && sudo apt-get install -y ca-certificates curl git nginx certbot
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker "$USER"
   newgrp docker
   docker compose version
   ```
3. **Configure a 2 GB Swap File on Ubuntu ARM64 (Required for 2 GB RAM instances before Docker builds):**
   ```bash
   # Check whether swap already exists
   swapon --show
   free -h

   # Create and activate /swapfile only if no active swap is present
   if [ -z "$(swapon --show --noheadings)" ]; then
     sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048 status=progress
     sudo chmod 600 /swapfile
     sudo mkswap /swapfile
     sudo swapon /swapfile
   fi

   # Persist swap across reboots without adding duplicate entries
   if ! grep -qF '/swapfile none swap sw 0 0' /etc/fstab; then
     echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
   fi

   # Verify active swap and permissions
   free -h
   swapon --show
   ```
4. **Clone the repo on the server:**
   ```bash
   git clone <YOUR_GITHUB_REPO_URL> /opt/cv-voice-platform
   cd /opt/cv-voice-platform
   ```

---

## 7. Database, Redis, and Environment Setup on the Server

1. Create server-only production env files from templates (never commit these files):
   ```bash
   cp .env.production.example .env.production
   cp backend/.env.production.example backend/.env.production
   chmod 600 .env.production backend/.env.production
   ```
2. Generate a Fernet master key (save safely; losing it makes encrypted DB credentials unreadable):
   ```bash
   python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
3. Edit `.env.production` and `backend/.env.production`:
   - Set strong `POSTGRES_PASSWORD` and `REDIS_PASSWORD` (matching across both files).
   - Set `DATABASE_URL` and `ALEMBIC_DATABASE_URL` to `@postgres:5432/cv_voice_platform`.
   - Set `REDIS_URL` to `redis://:<REDIS_PASSWORD>@redis:6379/0`.
   - Set `CORS_ORIGINS` to your exact Amplify URL (`https://main.<app-id>.amplifyapp.com`, comma-separated if you also have a custom frontend domain).
   - Set `VOBIZ_PUBLIC_WEBHOOK_BASE_URL=https://api.your-domain.com` and `VOBIZ_PUBLIC_WS_BASE_URL=wss://api.your-domain.com`.
   - Keep `TELEPHONY_ENABLED=false` during initial bring-up.

---

## 8. HTTPS / WSS Configuration (DNS + Certbot + Nginx)

1. Point your backend subdomain (`api.your-domain.com`) DNS **A record** to the EC2 **Elastic IP**.
2. Stop anything holding port `80`, obtain Let's Encrypt certs (using standalone Certbot before starting Compose Nginx):
   ```bash
   sudo certbot certonly --standalone -d api.your-domain.com --non-interactive --agree-tos -m ops@your-domain.com
   ```
3. Render your live Nginx config (never commit the rendered domain file if private, or keep it under `deploy/nginx.vobiz.prod.conf`):
   ```bash
   cp deploy/nginx.vobiz.prod.conf.example deploy/nginx.vobiz.prod.conf
   sed -i 's/api.your-domain.com/YOUR_REAL_API_DOMAIN/g' deploy/nginx.vobiz.prod.conf
   ```
4. Validate Nginx syntax, start PostgreSQL/Redis, run explicit migrations, and launch services:
   ```bash
   # Start database and Redis first
   docker compose --env-file .env.production -f docker-compose.prod.yml up -d postgres redis

   # Take a baseline backup before running migrations (recommended whenever upgrading an existing DB)
   mkdir -p backups
   TS=$(date -u +%Y%m%d_%H%M%S)
   docker compose --env-file .env.production -f docker-compose.prod.yml exec -T postgres \
     sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom' > "backups/cv_voice_${TS}.dump"

   # Run Alembic migrations EXPLICITLY (migrations never run automatically on normal restarts)
   docker compose --env-file .env.production -f docker-compose.prod.yml --profile migrate run --rm migrate

   # Build and start backend API (with embedded voice worker) and Nginx
   docker compose --env-file .env.production -f docker-compose.prod.yml up -d --build backend_api nginx
   docker compose --env-file .env.production -f docker-compose.prod.yml exec nginx nginx -t
   ```
   - `backend_api` injects `backend/.env.production` purely via Compose `env_file:` (no host file mount needed inside non-root containers) and verifies PostgreSQL `alembic_version` == repository head at startup.
   - `backend_api` runs with `--workers 1` and `--forwarded-allow-ips 127.0.0.1,172.16.0.0/12` (trusting only localhost and private Docker Compose bridge Nginx proxy subnets), and embeds `ConcurrentCampaignWorker` inside FastAPI lifespan (`stop_grace_period: 30s`) so HTTP webhooks, WSS media streams, and the worker share one `TelephonySessionRegistry`.

---

## 9. Vobiz Sandbox Configuration (After Domain & TLS Work)

1. Keep `TELEPHONY_ENABLED=false` until all checks below pass.
2. Open the Amplify UI (**Providers → Telephony**) or run the local encrypted setup flow against your server to store encrypted Vobiz credentials (`auth_id`, `auth_token`, `from_number`, `number_category`, `agent_calling_classification`).
3. Confirm at least one compliant phone number is provisioned on Vobiz (`GET /Account/{auth_id}/numbers` returns `>= 1` number matching `from_number`).
4. Check readiness from inside the EC2 host via SSH (blocked publicly with `403` by Nginx):
   ```bash
   docker compose --env-file .env.production -f docker-compose.prod.yml exec backend_api \
     curl -s http://127.0.0.1:8000/api/v1/telephony/vobiz/readiness
   ```
5. Only when `ready_for_sandbox_enable` is `true` and outbound sandbox test calls are approved, set `TELEPHONY_ENABLED=true` in `backend/.env.production` and restart `backend_api`.

---

## 10. How to Deploy Future Code Changes

- **Frontend changes:** Push to your GitHub branch (`git push origin main`) — AWS Amplify builds and deploys automatically.
- **Backend / voice engine changes (on EC2):**
  ```bash
  cd /opt/cv-voice-platform
  git pull origin main

  # 1. Always back up PostgreSQL BEFORE applying any schema migration
  mkdir -p backups
  TS=$(date -u +%Y%m%d_%H%M%S)
  docker compose --env-file .env.production -f docker-compose.prod.yml exec -T postgres \
    sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom' > "backups/cv_voice_${TS}.dump"

  # 2. Rebuild image and apply migrations explicitly when new migrations exist
  docker compose --env-file .env.production -f docker-compose.prod.yml --profile migrate build migrate backend_api
  docker compose --env-file .env.production -f docker-compose.prod.yml --profile migrate run --rm migrate

  # 3. Restart API (with embedded voice worker; ordinary up/restart never runs migrations automatically)
  docker compose --env-file .env.production -f docker-compose.prod.yml up -d backend_api
  ```

### Agent Playground (Browser-Based Voice Testing) Note

When updating an already-running EC2 deployment, re-sync `deploy/nginx.vobiz.prod.conf` from `deploy/nginx.vobiz.prod.conf.example` (replacing `api.your-domain.com` with your live backend hostname) so Nginx proxies `/api/v1/playground` and WebSocket `/ws/playground/` to `cv_voice_backend`:

```bash
cp deploy/nginx.vobiz.prod.conf.example deploy/nginx.vobiz.prod.conf
sed -i 's/api.your-domain.com/YOUR_REAL_API_DOMAIN/g' deploy/nginx.vobiz.prod.conf
docker compose --env-file .env.production -f docker-compose.prod.yml exec nginx nginx -t
docker compose --env-file .env.production -f docker-compose.prod.yml exec nginx nginx -s reload
```

Ensure `backend/.env.production` includes `PLAYGROUND_ENABLED=true`, `PLAYGROUND_MAX_CONCURRENT_SESSIONS=2`, and `CORS_ORIGINS=https://ai-voice-agent-using-cascade-architectur.amplify.app` (without trailing slash) so browser WebSocket Origin checks succeed.

---

## 11. How to Check Deployment Health

```bash
# Public health check (must return {"status":"ok", ...})
curl -s https://api.your-domain.com/api/v1/health

# Public docs and readiness MUST be blocked publicly (expect 404 and 403)
curl -s -o /dev/null -w "%{http_code}\n" https://api.your-domain.com/docs
curl -s -o /dev/null -w "%{http_code}\n" https://api.your-domain.com/api/v1/telephony/vobiz/readiness

# Container status and recent logs on EC2
docker compose --env-file .env.production -f docker-compose.prod.yml ps
docker compose --env-file .env.production -f docker-compose.prod.yml logs --tail=50 backend_api nginx
```

---

## 12. Database Backup, Restore & Failed Deployment Rollback

### Creating a timestamped PostgreSQL backup

```bash
cd /opt/cv-voice-platform
mkdir -p backups
TS=$(date -u +%Y%m%d_%H%M%S)
docker compose --env-file .env.production -f docker-compose.prod.yml exec -T postgres \
  sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom' > "backups/cv_voice_${TS}.dump"
ls -lh "backups/cv_voice_${TS}.dump"
```

### Safe database restore procedure

> **WARNING — DESTRUCTIVE OPERATION:** Restoring a dump with `--clean` drops and recreates existing tables/rows and overwrites any data written after the backup timestamp. Always stop `backend_api` first, take a safety snapshot of the current database if recoverable, and test restores on staging before touching production.

```bash
# 1. Stop API and embedded worker so no connections modify data during restore
docker compose --env-file .env.production -f docker-compose.prod.yml stop backend_api

# 2. Restore from chosen timestamped dump (replace <DUMP_FILE> carefully)
docker compose --env-file .env.production -f docker-compose.prod.yml exec -T postgres \
  sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists --no-owner' < "backups/<DUMP_FILE>"

# 3. Verify Alembic revision and table counts after restore
docker compose --env-file .env.production -f docker-compose.prod.yml --profile migrate run --rm migrate alembic -c /app/backend/alembic.ini current
docker compose --env-file .env.production -f docker-compose.prod.yml exec -T postgres \
  sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT version_num FROM alembic_version;"'
```

### Rolling back application code or schema

- **Frontend (AWS Amplify):** In Amplify Console → **Deployments**, click **Redeploy this version** on the last green build.
- **Backend / Embedded Worker (EC2):**
  ```bash
  cd /opt/cv-voice-platform
  git log -n 5 --oneline
  git checkout <LAST_KNOWN_GOOD_COMMIT>
  docker compose --env-file .env.production -f docker-compose.prod.yml up -d --build backend_api
  ```
- **If rolling back a schema migration:** Take a fresh backup first, then either restore your pre-migration dump or run an explicit Alembic downgrade:
  ```bash
  docker compose --env-file .env.production -f docker-compose.prod.yml --profile migrate run --rm migrate \
    alembic -c /app/backend/alembic.ini downgrade -1
  ```
  Restart `backend_api` and confirm `curl -s https://api.your-domain.com/api/v1/health` reports `"status": "ok"`.
- **Emergency Telephony Kill Switch:** Set `TELEPHONY_ENABLED=false` in `backend/.env.production` and run:
  `docker compose --env-file .env.production -f docker-compose.prod.yml up -d backend_api`
