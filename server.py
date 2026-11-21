"""
Drug Response Prediction API (for Render)
-----------------------------------------
POST /api/predict   {"patients": [{"id": "HNC061", "values": {"BAX": 27.1, ...}}]}
GET  /api/config    gene list
GET  /              health check

All models are loaded once at start-up in a compact format (made by
prepare_models.py), so the service fits in Render's free 512 MB and answers fast.
"""
import os, json, math
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(HERE, "models"))
PORT = int(os.environ.get("PORT", 8000))
# Websites allowed to call this API ("*" = any). For production set e.g. https://your-app.vercel.app
ALLOW_ORIGIN = os.environ.get("ALLOW_ORIGIN", "*")

DIRECTION = {
    "BAX": "up", "TPF53": "up", "GSK3B": "up", "CDKN1A": "up", "MAPK8": "up",
    "PTEN": "up", "TGM2": "up", "CAS9": "up", "RB1": "up",
    "ABCG2": "down", "CXCL8": "down", "CXCL12": "down", "SLC7A5": "down", "CDK2": "down",
    "STAT3": "down", "JUN": "down", "AURKA": "down", "XPC": "down", "CCR5": "down",
    "MSH2": "down", "SLC10A1": "down", "AXL": "down", "VEGFA": "down", "IL-6": "down",
}
ALIASES = {"TGM3": "TGM2", "TP53": "TPF53", "IL6": "IL-6"}       # entered name -> model name
DISPLAY = {"TGM2": "TGM3", "TPF53": "TP53"}                      # model name -> shown name

INFO = json.load(open(os.path.join(MODEL_DIR, "model_info.json")))
GENES, DRUGS = INFO["genes_in_order"], INFO["drugs"]
assert not [g for g in GENES if g not in DIRECTION], "direction missing for some genes"
MAX_PATIENTS = 500


def forest_predict(a, Xs):
    """ExtraTrees prediction from the compact arrays (identical to sklearn's predict)."""
    X32 = Xs.astype(np.float32)
    idx = np.repeat(a["roots"][:, None], X32.shape[0], axis=1)
    rows = np.arange(X32.shape[0])[None, :]
    while True:
        lf = a["left"][idx]
        inner = lf != -1
        if not inner.any():
            break
        go_left = X32[rows, np.maximum(a["feat"][idx], 0)] <= a["thr"][idx]
        idx = np.where(inner, np.where(go_left, lf, a["right"][idx]), idx)
    return a["val"][idx].mean(axis=0)


MODELS = {}
for d in DRUGS:
    z = np.load(os.path.join(MODEL_DIR, f"{d}_extratrees.npz"))
    et = {g: {k: z[f"{g}|{k}"] for k in ("feat", "thr", "left", "right", "val", "roots", "stat", "mean", "scale")}
          for g in GENES}
    MODELS[d] = {"et": et, "other": joblib.load(os.path.join(MODEL_DIR, f"{d}_other_models.joblib"))}


def predict_gene(d, g, X):
    """Final model = average of ExtraTrees, SVR and CatBoost."""
    a = MODELS[d]["et"][g]
    Xs = (np.where(np.isnan(X.values), a["stat"], X.values) - a["mean"]) / a["scale"]
    preds = [forest_predict(a, Xs)] + [m.predict(X) for m in MODELS[d]["other"][g].values()]
    return np.mean(preds, axis=0)


def internal_name(name):
    up = str(name).strip().upper()
    if up.endswith("-5"):
        up = up[:-2]
    if up in ALIASES:
        return ALIASES[up]
    return next((g for g in GENES if g.upper() == up), None)


def predict(patients):
    rows, ids, warnings = [], [], []
    for i, p in enumerate(patients[:MAX_PATIENTS]):
        pid = str(p.get("id") or f"Patient {i + 1}").strip()
        vals = {}
        for k, v in (p.get("values") or {}).items():
            g = internal_name(k)
            try:
                if g and math.isfinite(float(v)):
                    vals[g] = float(v)
            except (TypeError, ValueError):
                pass
        miss = [DISPLAY.get(g, g) for g in GENES if g not in vals]
        if len(miss) == len(GENES):
            warnings.append(f"{pid}: no valid gene values - skipped")
            continue
        if miss:
            warnings.append(f"{pid}: {len(miss)} gene(s) missing ({', '.join(miss)})")
        rows.append([vals.get(g, np.nan) for g in GENES])
        ids.append(pid)
    if not rows:
        return {"results": [], "warnings": warnings}

    X = pd.DataFrame(rows, columns=GENES, index=ids)
    out = {pid: [] for pid in ids}
    for d in DRUGS:
        pred = {g: predict_gene(d, g, X) for g in GENES}
        for k, pid in enumerate(ids):
            genes = []
            for g in GENES:
                c = X.loc[pid, g]
                if not np.isfinite(c):
                    continue                          # gene not entered: not counted
                fc = 2.0 ** (-(pred[g][k] - c))
                ok = fc > 1 if DIRECTION[g] == "up" else fc < 1
                genes.append({"gene": DISPLAY.get(g, g), "fold_change": round(float(fc), 4),
                              "status": "responding" if ok else "opposing"})
            out[pid].append({"drug": d, "genes": genes,
                             "positive": sum(x["status"] == "responding" for x in genes),
                             "opposing": sum(x["status"] == "opposing" for x in genes)})
    results = []
    for pid in ids:
        top = max(x["positive"] for x in out[pid])
        results.append({"id": pid, "drugs": out[pid], "total_genes": len(GENES),
                        "best": [x["drug"] for x in out[pid] if x["positive"] == top], "best_count": top})
    return {"results": results, "warnings": warnings}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", ALLOW_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self._send(204, {})

    def do_HEAD(self):
        self._send(200, {})

    def do_GET(self):
        if self.path == "/api/config":
            return self._send(200, {"genes": [DISPLAY.get(g, g) for g in GENES], "drugs": DRUGS})
        if self.path in ("/", "/health", "/api/health"):
            return self._send(200, {"status": "ok"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 5_000_000:
                return self._send(413, {"error": "request too large"})
            self._send(200, predict(json.loads(self.rfile.read(n) or b"{}").get("patients", [])))
        except Exception as e:
            self._send(400, {"error": str(e)})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Drug prediction API on port {PORT} ({len(DRUGS)} drugs, {len(GENES)} genes)")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
