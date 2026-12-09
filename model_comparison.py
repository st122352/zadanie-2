"""Scikit-learn comparisons, nested tuning, ROC and cross-meter validation.

Run: python model_comparison.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

from analysis import CLASSES, SEED, load_meter

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
CLASS_NAMES = ["Исправен", "Газ в потоке", "Условия установки", "Отложения"]
N_SPLITS, N_REPEATS = 5, 5


def model_set(seed: int) -> dict:
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "naive_bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=6,
            min_samples_leaf=1, class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def metric_row(y_true, y_pred, labels) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}


def binary_row(y_true, y_pred) -> dict:
    return {"accuracy":accuracy_score(y_true,y_pred),
            "balanced_accuracy":balanced_accuracy_score(y_true,y_pred),
            "precision_fault":precision_score(y_true,y_pred,zero_division=0),
            "recall_fault":recall_score(y_true,y_pred,zero_division=0),
            "f1_fault":f1_score(y_true,y_pred,zero_division=0)}


def search_rf(x, y, seed: int):
    estimator = RandomForestClassifier(class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    grid = {"n_estimators": [80, 160], "max_depth": [4, 8, None],
            "min_samples_leaf": [1, 3]}
    search = GridSearchCV(estimator, grid, scoring="balanced_accuracy",
        cv=StratifiedKFold(3, shuffle=True, random_state=seed), n_jobs=-1,
        refit=True, return_train_score=True)
    search.fit(x, y)
    rows = []
    for p, mean, sd, train in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"],
                                  search.cv_results_["std_test_score"], search.cv_results_["mean_train_score"]):
        rows.append({**p, "cv_balanced_accuracy": mean, "cv_sd": sd, "train_balanced_accuracy": train,
                     "selected": p == search.best_params_})
    return search, rows


def nested_binary_oof(x, y, seed: int):
    out = np.zeros(len(y), dtype=float)
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    param = {"n_estimators": [80, 160], "max_depth": [4, 8, None], "min_samples_leaf": [1, 3]}
    for fold, (train, test) in enumerate(outer.split(x, y)):
        inner = GridSearchCV(RandomForestClassifier(class_weight="balanced_subsample",
            random_state=seed+fold, n_jobs=-1), param, scoring="balanced_accuracy",
            cv=StratifiedKFold(3, shuffle=True, random_state=seed+fold), n_jobs=-1)
        inner.fit(x[train], y[train])
        out[test] = inner.best_estimator_.predict_proba(x[test])[:, list(inner.best_estimator_.classes_).index(1)]
    return out


def roc_svg(curves: list[tuple[str, np.ndarray, np.ndarray, float]], filename: Path, title: str) -> None:
    w, h, left, top, size = 760, 600, 110, 75, 430
    bits = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{w/2}" y="34" text-anchor="middle" font-family="Arial" font-size="18">{title}</text>']
    for v in np.linspace(0, 1, 6):
        x, y = left + v*size, top + (1-v)*size
        bits.extend([f'<line x1="{left}" y1="{y:.1f}" x2="{left+size}" y2="{y:.1f}" stroke="#ddd"/>',
                     f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+size}" stroke="#eee"/>'])
    bits.append(f'<line x1="{left}" y1="{top+size}" x2="{left+size}" y2="{top}" stroke="#999" stroke-dasharray="6,5"/>')
    palette = ["#2676b8", "#e17c24", "#278764", "#aa4b6b"]
    for i, (name, fpr, tpr, auc) in enumerate(curves):
        pts = " ".join(f"{left+x*size:.1f},{top+(1-y)*size:.1f}" for x, y in zip(fpr, tpr))
        bits.append(f'<polyline points="{pts}" fill="none" stroke="{palette[i%len(palette)]}" stroke-width="3"/>')
        ly = top + 25 + i*25
        bits.append(f'<text x="{left+size+24}" y="{ly}" font-family="Arial" font-size="13" fill="{palette[i%len(palette)]}">{name}: AUC={auc:.3f}</text>')
    bits.extend([f'<line x1="{left}" y1="{top+size}" x2="{left+size}" y2="{top+size}" stroke="#333"/>',
                 f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+size}" stroke="#333"/>',
                 f'<text x="{left+size/2}" y="{top+size+40}" text-anchor="middle" font-family="Arial" font-size="14">Доля ложноположительных результатов</text>',
                 f'<text x="25" y="{top+size/2}" transform="rotate(-90 25 {top+size/2})" text-anchor="middle" font-family="Arial" font-size="14">Доля верно выявленных отказов</text>', '</svg>'])
    filename.write_text("\n".join(bits), encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    meters = {m: load_meter(m) for m in ("C", "D")}
    fold_rows, summary, transfer, grid_summary = [], [], [], []
    for meter, (x, y4) in meters.items():
        for task, y, labels in [("four_class", y4, np.asarray(CLASSES)), ("fault_detection", (y4 != 1).astype(int), np.array([0, 1]))]:
            cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
            for name, estimator in model_set(SEED).items():
                scoring={"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "macro_f1": "f1_macro"}
                if task == "fault_detection": scoring["f1_fault"]="f1"
                scores = cross_validate(estimator, x, y, cv=cv, scoring=scoring,
                    return_train_score=True, n_jobs=1)
                for j in range(len(scores["test_accuracy"])):
                    row={"task":task,"meter":meter,"model":name,"repeat_fold":j+1,
                         "train_balanced_accuracy":scores["train_balanced_accuracy"][j],
                         "accuracy":scores["test_accuracy"][j],
                         "balanced_accuracy":scores["test_balanced_accuracy"][j],
                         "macro_f1":scores["test_macro_f1"][j]}
                    if task=="fault_detection": row["f1_fault"]=scores["test_f1_fault"][j]
                    fold_rows.append(row)
                smry={"task":task,"meter":meter,"model":name,
                    **{metric:float(np.mean(scores[f"test_{metric}"])) for metric in ("accuracy","balanced_accuracy","macro_f1")},
                    "balanced_accuracy_sd":float(np.std(scores["test_balanced_accuracy"],ddof=1)),
                    "train_balanced_accuracy":float(np.mean(scores["train_balanced_accuracy"]))}
                if task=="fault_detection": smry["f1_fault"]=float(np.mean(scores["test_f1_fault"]))
                summary.append(smry)
        # Always-no and always-yes baselines are explicit for binary fault detection.
        yb=(y4!=1).astype(int)
        for name, pred in (("always_no_fault", np.zeros(len(yb),int)),("always_fault",np.ones(len(yb),int))):
            summary.append({"task":"fault_detection","meter":meter,"model":name,**metric_row(yb,pred,[0,1]),
                            "balanced_accuracy_sd":0.0,"train_balanced_accuracy":np.nan})

        # Tune the forest only within the source meter; no target-meter outcomes enter selection.
        for task, y in [("four_class", y4), ("fault_detection", (y4!=1).astype(int))]:
            search, rows=search_rf(x,y,SEED+(0 if meter=="C" else 100)+(0 if task=="four_class" else 1))
            write_csv(RESULTS/f"grid_{meter}_{task}.csv",rows)
            grid_summary.append({"task":task,"meter":meter,"best_params":str(search.best_params_),
                                 "source_cv_balanced_accuracy":search.best_score_})

    # Nested out-of-fold ROC for binary diagnosis avoids using each record to fit its own score.
    cv_curves=[]; transfer_curves=[]; roc_rows=[]
    for meter,(x,y4) in meters.items():
        yb=(y4!=1).astype(int)
        scores=nested_binary_oof(x,yb,SEED+(0 if meter=="C" else 100))
        fpr,tpr,_=roc_curve(yb,scores); auc=roc_auc_score(yb,scores)
        cv_curves.append((f"{meter}, nested CV",fpr,tpr,auc))
        roc_rows.extend({"evaluation":f"CV_{meter}","fpr":a,"tpr":b,"auc":auc} for a,b in zip(fpr,tpr))
    for source,target in (("C","D"),("D","C")):
        xs,ys4=meters[source]; xt,yt4=meters[target]
        ys=(ys4!=1).astype(int); yt=(yt4!=1).astype(int)
        # Compare every classifier on the other device before interpreting the tuned forest.
        for task, source_y, target_y, labels in (
            ("four_class",ys4,yt4,np.asarray(CLASSES)),
            ("fault_detection",ys,yt,np.array([0,1]))):
            for name, estimator in model_set(SEED+500).items():
                estimator.fit(xs,source_y)
                pred=estimator.predict(xt)
                detail=binary_row(target_y,pred) if task=="fault_detection" else metric_row(target_y,pred,labels)
                transfer.append({"task":task,"source_meter":source,"target_meter":target,
                                 "model":name,"chance_balanced_accuracy":1/len(labels),**detail})
            if task=="fault_detection":
                for name,pred in (("always_no_fault",np.zeros(len(target_y),int)),
                                  ("always_fault",np.ones(len(target_y),int))):
                    transfer.append({"task":task,"source_meter":source,"target_meter":target,
                                     "model":name,"chance_balanced_accuracy":0.5,
                                     **binary_row(target_y,pred)})
        search,_=search_rf(xs,ys,SEED+300+(0 if source=="C" else 1))
        score=search.best_estimator_.predict_proba(xt)[:,list(search.best_estimator_.classes_).index(1)]
        fpr,tpr,_=roc_curve(yt,score); auc=roc_auc_score(yt,score)
        transfer_curves.append((f"{source} to {target}, transfer",fpr,tpr,auc))
        roc_rows.extend({"evaluation":f"{source}_to_{target}","fpr":a,"tpr":b,"auc":auc} for a,b in zip(fpr,tpr))
        pred=search.best_estimator_.predict(xt)
        transfer.append({"task":"fault_detection","source_meter":source,"target_meter":target,
                         "model":"tuned_random_forest","chance_balanced_accuracy":0.5,
                         **binary_row(yt,pred),"roc_auc":auc,"best_params":str(search.best_params_)})
    write_csv(RESULTS/"model_comparison_folds.csv",fold_rows)
    write_csv(RESULTS/"model_comparison_summary.csv",summary)
    write_csv(RESULTS/"model_transfer.csv",transfer)
    write_csv(RESULTS/"grid_search_summary.csv",grid_summary)
    write_csv(RESULTS/"binary_roc_points.csv",roc_rows)
    roc_svg(cv_curves+transfer_curves,FIGURES/"binary_roc_curves.svg","ROC: выявление неисправности")
    print("CV averages:")
    for row in summary: print(row)
    print("ROC AUC:",[(name,round(auc,3)) for name,_,_,auc in cv_curves+transfer_curves])


if __name__ == "__main__":
    main()
