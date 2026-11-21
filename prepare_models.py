"""
Run this ONCE on your computer, in the same environment as Step 1.

It converts your trained models into a small, fast format for Render:
  * ExtraTrees (the large part) -> plain number arrays (.npz), identical predictions
  * SVR + CatBoost              -> kept as they are (small)
It then CHECKS that the converted models give the same predictions as the originals,
and writes requirements.txt + .python-version with your exact library versions.
"""
import os, sys, json
import numpy as np
import pandas as pd
import joblib
from importlib.metadata import version

SRC = r"C:\Users\linge\Documents\AI AND ML\Tumor Full\Tumor grade 60 samples\Predicting drug values\Final pipeline for predictin drugs\models"
HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, "models")
os.makedirs(DST, exist_ok=True)

info = json.load(open(os.path.join(SRC, "model_info.json")))
GENES, DRUGS = info["genes_in_order"], info["drugs"]
slim = {k: info[k] for k in ("genes_in_order", "drugs", "models", "combination", "target", "features")}
json.dump(slim, open(os.path.join(DST, "model_info.json"), "w"), indent=2)   # no patient IDs


def split_pipeline(pipe):
    """Pipeline = SimpleImputer -> StandardScaler -> model."""
    imp, sc, est = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[-1][1]
    return imp.statistics_.astype(float), sc.mean_.astype(float), sc.scale_.astype(float), est


def flatten_forest(forest):
    """All trees of one ExtraTrees model -> one set of arrays with global node indices."""
    feat, thr, left, right, val, roots, off = [], [], [], [], [], [], 0
    for t in forest.estimators_:
        tr = t.tree_
        l, r = tr.children_left.copy(), tr.children_right.copy()
        leaf = l == -1
        l[~leaf] += off; r[~leaf] += off
        l[leaf] = -1; r[leaf] = -1
        feat.append(tr.feature.astype(np.int32)); thr.append(tr.threshold.astype(np.float64))
        left.append(l.astype(np.int32)); right.append(r.astype(np.int32))
        val.append(tr.value[:, 0, 0].astype(np.float64)); roots.append(off)
        off += tr.node_count
    return dict(feat=np.concatenate(feat), thr=np.concatenate(thr), left=np.concatenate(left),
                right=np.concatenate(right), val=np.concatenate(val), roots=np.array(roots, np.int64))


def forest_predict(a, Xs):
    """Same as ExtraTreesRegressor.predict on already-imputed+scaled X."""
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


rng = np.random.RandomState(0)
for d in DRUGS:
    orig = joblib.load(os.path.join(SRC, f"{d}_models.joblib"))
    arrays, small = {}, {}
    for g in GENES:
        ms = orig[g]
        stat, mean, scale, et = split_pipeline(ms["ExtraTrees"])
        a = flatten_forest(et)
        for k, v in a.items():
            arrays[f"{g}|{k}"] = v
        arrays[f"{g}|stat"], arrays[f"{g}|mean"], arrays[f"{g}|scale"] = stat, mean, scale
        small[g] = {k: v for k, v in ms.items() if k != "ExtraTrees"}

        # ---- check: converted ExtraTrees == original ----
        X = pd.DataFrame(rng.uniform(20, 38, (25, len(GENES))), columns=GENES)
        X.iloc[0, 3] = np.nan
        Xs = (np.where(np.isnan(X.values), stat, X.values) - mean) / scale
        diff = np.abs(forest_predict(a, Xs) - ms["ExtraTrees"].predict(X)).max()
        assert diff < 1e-9, f"{d}/{g}: converted model differs by {diff}"

    np.savez_compressed(os.path.join(DST, f"{d}_extratrees.npz"), **arrays)
    joblib.dump(small, os.path.join(DST, f"{d}_other_models.joblib"), compress=3)
    mb = (os.path.getsize(os.path.join(DST, f"{d}_extratrees.npz")) +
          os.path.getsize(os.path.join(DST, f"{d}_other_models.joblib"))) / 1e6
    print(f"{d}: converted and verified (identical predictions) - {mb:.1f} MB")

pk = ["numpy", "pandas", "scikit-learn", "catboost", "joblib"]
open(os.path.join(HERE, "requirements.txt"), "w").write("\n".join(f"{p}=={version(p)}" for p in pk) + "\n")
open(os.path.join(HERE, ".python-version"), "w").write("%d.%d.%d\n" % sys.version_info[:3])
print("\nrequirements.txt:\n" + open(os.path.join(HERE, "requirements.txt")).read())
print("Python version:", "%d.%d.%d" % sys.version_info[:3])
print("\nDone. The 'models' folder is ready to push to your PRIVATE repo.")
