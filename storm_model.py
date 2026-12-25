#!/usr/bin/env python3
"""Daily supervised calibration of local storm evidence against NWS warnings."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from plot_theme import COLORS, add_figure_header, apply_weather_plot_theme

apply_weather_plot_theme()


FEATURE_COLUMNS = [
    "Pressure_Change_1h_hPa", "Pressure_Change_3h_hPa",
    "Humidity_Change_1h_percent", "Temperature_Change_1h_C",
    "Daylight_Lux_Ratio", "Pressure_Component", "Humidity_Component",
    "Temperature_Component", "Light_Component", "Convergence_Component",
]
# Watches and statements are context, not confirmation that severe weather was
# occurring at the station. These warning polygons provide the training target.
CONFIRMED_WARNING_CATEGORIES = {
    "tornado_warning", "severe_thunderstorm_warning",
}
# Raise this when the meaning of the score components changes: the forest is then
# retrained at once. 2: changes are judged against the usual change at that hour.
SCORE_VERSION = 2
PREWARNING_HORIZON = pd.Timedelta(hours=3)
TARGET_DESCRIPTION = "A qualifying NWS warning begins within three hours or is active at the station"


def _atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def label_noaa_warnings(history: pd.DataFrame, alerts: pd.DataFrame) -> pd.Series:
    """Label station snapshots covered by an archived confirmed warning."""
    times = pd.to_datetime(history["Timestamp"], errors="coerce", utc=True)
    labels = pd.Series(0, index=history.index, dtype="int8")
    if alerts is None or alerts.empty:
        return labels
    selected = alerts[alerts["Category"].isin(CONFIRMED_WARNING_CATEGORIES)]
    for _, alert in selected.iterrows():
        start = alert.get("Onset")
        if pd.isna(start):
            start = alert.get("Effective")
        if pd.isna(start):
            start = alert.get("Sent")
        end = alert.get("Ends")
        if pd.isna(end):
            end = alert.get("Expires")
        if pd.notna(start) and pd.notna(end):
            labels.loc[(times >= start - PREWARNING_HORIZON) & (times <= end)] = 1
    return labels


def prepare_training_data(history: pd.DataFrame, alerts: pd.DataFrame):
    frame = history.copy()
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    # One sample per 15 minutes limits serial duplication while retaining the
    # time scale on which the local evidence changes.
    frame = frame.assign(Bucket=frame["Timestamp"].dt.floor("15min"))
    frame = frame.drop_duplicates("Bucket", keep="last")
    labels = label_noaa_warnings(frame, alerts)
    features = frame.reindex(columns=FEATURE_COLUMNS).apply(pd.to_numeric, errors="coerce")
    # Missing light is genuinely "unknown". Median imputation is learned only
    # from the available historical table and is saved with the model.
    medians = features.median().fillna(0.0)
    features = features.fillna(medians)
    return frame, features, labels, medians


def train_random_forest(history: pd.DataFrame, alerts: pd.DataFrame, random_state=42):
    frame, features, labels, medians = prepare_training_data(history, alerts)
    positives = int(labels.sum())
    report = {
        "samples": int(len(labels)), "positive_samples": positives,
        "confirmed_warning_events": int(alerts[alerts["Category"].isin(CONFIRMED_WARNING_CATEGORIES)]["Alert_ID"].nunique()) if not alerts.empty else 0,
        "target": TARGET_DESCRIPTION,
    }
    if len(labels) < 2 or labels.nunique() < 2:
        report.update({"status": "collecting", "reason": "Both confirmed-warning and quiet examples are required"})
        return None, report

    model = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample",
        max_features="sqrt", random_state=random_state, n_jobs=-1,
    )
    fold_metrics = []
    splits = min(5, max(2, len(labels) // 96))
    for train_index, test_index in TimeSeriesSplit(n_splits=splits).split(features):
        y_train, y_test = labels.iloc[train_index], labels.iloc[test_index]
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            continue
        candidate = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample",
            max_features="sqrt", random_state=random_state, n_jobs=-1,
        )
        candidate.fit(features.iloc[train_index], y_train)
        probability = candidate.predict_proba(features.iloc[test_index])[:, 1]
        prediction = probability >= .5
        fold_metrics.append({
            "roc_auc": roc_auc_score(y_test, probability),
            "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
            "precision": precision_score(y_test, prediction, zero_division=0),
            "recall": recall_score(y_test, prediction, zero_division=0),
        })
    model.fit(features, labels)
    model.feature_medians_ = medians.to_dict()
    report.update({
        "status": "trained",
        "training_start": frame["Timestamp"].min().isoformat(),
        "training_end": frame["Timestamp"].max().isoformat(),
        "feature_importance": dict(sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda item: item[1], reverse=True,
        )),
        "validation": {
            name: float(np.mean([fold[name] for fold in fold_metrics]))
            for name in ("roc_auc", "balanced_accuracy", "precision", "recall")
        } if fold_metrics else None,
        "validation_note": None if fold_metrics else "Not enough chronological folds containing both classes yet",
    })
    return model, report


def has_validated_skill(report: dict) -> bool:
    """Whether later-in-time validation found any warning period at the 50 % threshold.
    With precision and recall 0 the forest detected none, so its output is not published."""
    validation = report.get("validation") or {}
    return bool((validation.get("recall") or 0) > 0 and (validation.get("precision") or 0) > 0)


def predict_probability(model, outlook: dict) -> float:
    metrics, components = outlook["metrics"], outlook["components"]
    values = {
        "Pressure_Change_1h_hPa": metrics["pressure_change_1h_hpa"],
        "Pressure_Change_3h_hPa": metrics["pressure_change_3h_hpa"],
        "Humidity_Change_1h_percent": metrics["humidity_change_1h_percent"],
        "Temperature_Change_1h_C": metrics["temperature_change_1h_c"],
        "Daylight_Lux_Ratio": metrics["daylight_lux_ratio"],
        "Pressure_Component": components["pressure"],
        "Humidity_Component": components["humidity"],
        "Temperature_Component": components["temperature"],
        "Light_Component": components["light"],
        "Convergence_Component": components["convergence"],
    }
    row = [model.feature_medians_.get(name, 0.0) if values[name] is None else values[name] for name in FEATURE_COLUMNS]
    return float(model.predict_proba(pd.DataFrame([row], columns=FEATURE_COLUMNS))[0, 1])


def plot_training_diagnostics(history, alerts, report, destination, local_tz=None) -> None:
    frame, _, labels, _ = prepare_training_data(history, alerts)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10))

    score = pd.to_numeric(frame.get("Score"), errors="coerce")
    score = score.mask(frame["Timestamp"].diff() > pd.Timedelta(minutes=30))
    axes[0].plot(frame["Timestamp"], score, color=COLORS["red"], linewidth=1.8, label="Local evidence score")
    labelled_once = False
    active_start = None
    for timestamp, value in zip(frame["Timestamp"], labels):
        if value and active_start is None:
            active_start = timestamp
        elif not value and active_start is not None:
            axes[0].axvspan(active_start, timestamp, color=COLORS["amber"], alpha=.25,
                            label="NOAA warning target" if not labelled_once else None)
            labelled_once, active_start = True, None
    if active_start is not None:
        axes[0].axvspan(active_start, frame["Timestamp"].iloc[-1], color=COLORS["amber"], alpha=.25,
                        label="NOAA warning target" if not labelled_once else None)
    axes[0].set_ylabel("score / 100")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Training Labels and Local Score")
    axes[0].legend(loc="upper left")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M", tz=local_tz))

    counts = [int((labels == 0).sum()), int((labels == 1).sum())]
    bars = axes[1].bar(["Quiet", "Warning within 3h / active"], counts,
                       color=[COLORS["green"], COLORS["amber"]], width=.55)
    axes[1].bar_label(bars, padding=3)
    axes[1].set_ylabel("15-minute snapshots")
    axes[1].set_title("Available Training Classes")

    importance = report.get("feature_importance") or {}
    validation = report.get("validation") or {}
    if importance:
        names = list(importance)[:10][::-1]
        labels = [name.replace("_", " ").replace(" hPa", " (hPa)").replace(" percent", "") for name in names]
        axes[2].barh(labels, [importance[name] for name in names], color=COLORS["teal"])
        axes[2].set_xlabel("random-forest importance")
        axes[2].set_title("Learned Feature Importance")
        if validation:
            summary = "  ".join(f"{name.replace('_', ' ')} {value:.2f}" for name, value in validation.items())
            axes[2].text(.99, .02, summary, transform=axes[2].transAxes, ha="right", va="bottom", fontsize=9)
    else:
        axes[2].axis("off")
        axes[2].text(.5, .55, "FEATURE IMPORTANCE PENDING", transform=axes[2].transAxes,
                     ha="center", va="center", fontsize=16, color=COLORS["green"], weight="bold")
        axes[2].text(.5, .42, "The first confirmed warning will provide the missing positive class.",
                     transform=axes[2].transAxes, ha="center", va="center", color=COLORS["muted"])

    add_figure_header(fig, "STORM MODEL TRAINING DIAGNOSTICS")
    fig.tight_layout(rect=(0, 0, 1, .945), pad=.9)
    destination = Path(destination)
    temporary = destination.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=120)
    plt.close(fig)
    os.replace(temporary, destination)


def update_daily_model(history, alerts, outlook, base_dir, now=None, local_tz=None) -> dict:
    base = Path(base_dir)
    report_path = base / "storm_model_report.json"
    model_path = base / "storm_warning_forest.pkl"
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    previous = {}
    if report_path.exists():
        try:
            previous = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
    confirmed_events = int(alerts[alerts["Category"].isin(CONFIRMED_WARNING_CATEGORIES)]["Alert_ID"].nunique()) if not alerts.empty else 0
    if (previous.get("last_attempt_date") != str(now.date())
            or previous.get("target") != TARGET_DESCRIPTION
            or previous.get("score_version") != SCORE_VERSION
            or previous.get("confirmed_warning_events") != confirmed_events):
        model, report = train_random_forest(history, alerts)
        report.update({"score_version": SCORE_VERSION, "last_attempt_date": str(now.date()), "updated_at": now.isoformat()})
        if model is not None:
            temporary = model_path.with_suffix(".pkl.tmp")
            with temporary.open("wb") as handle:
                pickle.dump(model, handle)
            os.replace(temporary, model_path)
        _atomic_json(report, report_path)
        previous = report
    if not has_validated_skill(previous):
        previous["current_probability"] = None
        previous["probability_withheld"] = "No confirmed warning period was detected in chronological validation"
    elif model_path.exists():
        try:
            with model_path.open("rb") as handle:
                model = pickle.load(handle)
            previous["current_probability"] = round(100 * predict_probability(model, outlook), 1)
        except Exception as exc:
            previous["prediction_error"] = f"{type(exc).__name__}: {exc}"
    else:
        previous["current_probability"] = None
    plot_training_diagnostics(
        history, alerts, previous, base / "storm_model_diagnostics.png", local_tz,
    )
    return previous
