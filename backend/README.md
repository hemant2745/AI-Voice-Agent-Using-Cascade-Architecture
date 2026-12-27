# College Vidya AI Voice Calling Platform — Backend (Phase 3)

Isolated FastAPI + PostgreSQL + Redis control plane preserving the existing Python Cascade voice engine untouched.

## Local Execution Commands (Windows PowerShell)

### 1. Start PostgreSQL and Redis (Docker Desktop required)
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent"
docker compose up -d
```

### 2. Create backend virtual environment & install dependencies
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent\backend"
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
```

### 3. Configure `backend/.env`
```powershell
Copy-Item .env.example .env
# Generate a Fernet key and paste into CREDENTIAL_ENCRYPTION_KEY inside backend/.env:
.venv\Scripts\python.exe -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 4. Run Alembic database migrations (PostgreSQL running)
```powershell
.venv\Scripts\alembic.exe upgrade head
```

### 5. Start FastAPI backend
```powershell
.venv\Scripts\uvicorn.exe app.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Start Next.js frontend (in a second terminal)
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent\frontend"
# Optional: set NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 in frontend/.env.local
npm.cmd run dev
```

### 7. Run isolated backend tests (uses isolated test DB, zero live calls)
```powershell
cd "D:\post admission tool python\College-Vidya-Post-Admission-Agent\backend"
.venv\Scripts\pytest.exe -q
```

## Local URLs
- **Frontend:** `http://localhost:3000`
- **Backend API:** `http://localhost:8000`
- **Swagger Docs:** `http://localhost:8000/docs`
