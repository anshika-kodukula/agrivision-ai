# 🌿 AgriVision AI

AI-powered plant disease diagnosis. Upload a photo of a leaf and get an instant
prediction across **38 PlantVillage classes** (14 crop species), complete with
confidence score, severity rating, symptoms, causes, treatment, and prevention
guidance — plus a downloadable PDF report and full diagnosis history.

**Stack**
- Frontend: React + TypeScript + Vite + Tailwind CSS
- Backend: FastAPI + TensorFlow (Keras) + SQLAlchemy
- Auth: JWT (email + password)
- Reports: PDF generation via ReportLab
- Deployment: Vercel (frontend) + Render (backend)

---

## 1. Project structure

```
agrivision-ai/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app entrypoint
│   │   ├── config.py            # Settings (env vars)
│   │   ├── database.py          # SQLAlchemy engine/session
│   │   ├── models.py            # ORM models (User, Diagnosis)
│   │   ├── schemas.py           # Pydantic request/response schemas
│   │   ├── security.py          # Password hashing + JWT
│   │   ├── deps.py              # get_current_user dependency
│   │   ├── ml/
│   │   │   ├── model_loader.py  # Loads .keras model, runs inference
│   │   │   └── disease_info.py  # Knowledge base for all 38 classes
│   │   ├── routers/
│   │   │   ├── auth.py          # /api/auth/register, /login, /me
│   │   │   ├── predict.py       # /api/predict, /api/health
│   │   │   └── history.py       # /api/history CRUD + PDF report
│   │   └── pdf/
│   │       └── report_generator.py
│   ├── model/
│   │   ├── README.md            # Reference training script
│   │   └── plant_disease_model.keras   # ⚠️ you provide this (see below)
│   ├── requirements.txt
│   ├── .env.example
│   ├── Dockerfile
│   └── render.yaml
└── frontend/
    ├── src/
    │   ├── components/          # Navbar, UploadCard, ResultCard, etc.
    │   ├── pages/                # Landing, Login, Register, Diagnose, History, About
    │   ├── context/              # AuthContext, ThemeContext (dark mode)
    │   ├── lib/                  # api.ts (axios client), utils.ts
    │   └── types/                # Shared TypeScript types
    ├── package.json
    ├── vite.config.ts
    ├── tailwind.config.js
    ├── tsconfig*.json
    ├── vercel.json
    └── .env.example
```

---

## 2. ⚠️ About the model file

This repository ships the **full inference pipeline** (loading, preprocessing,
prediction, and a complete symptoms/causes/treatment/prevention knowledge base
for all 38 PlantVillage classes) but **does not include a trained model
binary** — a `.keras` weights file doesn't belong in a generated response and
would either be a non-functional stub or require bundling someone else's
copyrighted training run.

To make predictions work, put a trained model at:

```
backend/model/plant_disease_model.keras
```

`backend/model/README.md` includes a ready-to-run reference training script
(MobileNetV2 transfer learning on the public PlantVillage / "New Plant
Diseases Dataset" from Kaggle, 38 classes, ~30-45 min on a Colab GPU). The
model's output layer must be a 38-unit softmax in the exact class order
defined in `backend/app/ml/disease_info.py::CLASS_NAMES`.

Until a model file is present, `/api/predict` returns a `503` with a clear
message, and `/api/health` reports `"model_ready": false` — the rest of the
app (auth, history, UI) works normally.

---

## 3. Local development

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # edit values as needed
# place your trained model at model/plant_disease_model.keras
uvicorn app.main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

### Frontend

```bash
cd frontend
npm install
cp .env.example .env                 # VITE_API_BASE_URL=http://localhost:8000
npm run dev
```

App: `http://localhost:5173`

---

## 4. Environment variables

### `backend/.env`
| Variable | Description | Default |
|---|---|---|
| `SECRET_KEY` | JWT signing secret — **change in production** | dev placeholder |
| `ALGORITHM` | JWT algorithm | `HS256` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | Token lifetime | `60` |
| `DATABASE_URL` | SQLite locally, Postgres in production | `sqlite:///./agrivision.db` |
| `FRONTEND_ORIGIN` | Allowed CORS origin | `http://localhost:5173` |
| `MODEL_PATH` | Path to the `.keras` model | `model/plant_disease_model.keras` |
| `MODEL_INPUT_SIZE` | Model input resolution | `224` |
| `CONFIDENCE_THRESHOLD` | Reserved for UI-side low-confidence warnings | `0.55` |

### `frontend/.env`
| Variable | Description |
|---|---|
| `VITE_API_BASE_URL` | Base URL of the FastAPI backend |

---

## 5. Deployment

### Backend → Render
1. Push this repo to GitHub.
2. In Render, choose **New → Blueprint** and point it at the repo — `backend/render.yaml`
   defines the web service and a free Postgres database automatically.
3. Set `FRONTEND_ORIGIN` to your deployed Vercel URL in the Render dashboard.
4. Upload/commit your trained `.keras` file to `backend/model/` (or mount it via a
   Render disk) before going live — the API works but returns 503 on `/api/predict`
   without it.

Alternatively, deploy with the included `backend/Dockerfile`.

### Frontend → Vercel
1. Import the repo in Vercel, set the **root directory** to `frontend`.
2. Vercel auto-detects Vite; `vercel.json` is already configured with the SPA rewrite.
3. Add an environment variable: `VITE_API_BASE_URL` = your Render backend URL.
4. Deploy.

---

## 6. Key features

- 🔐 **Authentication** — email/password signup & login, JWT-protected routes
- 📷 **Image upload** — drag-and-drop or click-to-browse, JPG/PNG/WEBP up to 8MB
- 🧠 **38-class prediction** — crop, disease, confidence score, top-3 alternatives
- 🩺 **Full diagnosis detail** — severity, symptoms, causes, treatment, prevention
- 📄 **PDF reports** — branded, downloadable report per diagnosis
- 🕓 **Diagnosis history** — per-user history with delete + re-download
- 🌓 **Dark mode** — persisted, system-aware
- 📱 **Responsive UI** — mobile-first Tailwind layout throughout

## 7. Notes on production hardening

Before shipping to real users, consider: switching SQLite → managed Postgres
(already wired via `DATABASE_URL`), moving uploaded images to S3/Cloud Storage
instead of local disk, adding rate limiting on `/api/predict`, adding refresh
tokens/token rotation, and adding Alembic migrations instead of
`create_all()`.
# agrivision-ai
