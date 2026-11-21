# Drug Response Prediction API

Python service that predicts treated gene expression from 24 control Ct values and ranks
PTX, CDDP, DTX, MTX and 5-FU. Used by the "Drug prediction" tab of the OSCC Gene Explorer.

**Keep this repository PRIVATE** – the `models` folder is derived from patient data.

## Endpoints
- `GET  /health` – status
- `GET  /api/config` – gene list
- `POST /api/predict` – `{"patients": [{"id": "HNC061", "values": {"BAX": 27.1, "TGM3": 30.2, ...}}]}`

## Update the models
1. Retrain (Step 1 notebook).
2. `python prepare_models.py` (converts + verifies, rewrites `models/` and `requirements.txt`).
3. Commit and push – Render redeploys automatically.

## Run locally
    python server.py            # http://localhost:8000
    set PORT=8001 && python server.py   (Windows, if 8000 is busy)
