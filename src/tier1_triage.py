from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
import shap

from src.clinical_schema import (
    ALL_TIER1_FEATURES,
    AVAILABILITY_REGIMES,
    IDX_TO_CLASS,
    TIER1_CLASSES,
    TREATABLE_TRAIT_DOMAINS,
)


def apply_availability_mask(
    df: pd.DataFrame,
    regime: str,
    intra_drop_prob: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Masks features outside the target clinical availability regime to NaN."""
    allowed = set(AVAILABILITY_REGIMES[regime])
    out = df[ALL_TIER1_FEATURES].copy()

    for col in ALL_TIER1_FEATURES:
        if col not in allowed:
            out[col] = np.nan

    if intra_drop_prob > 0.0 and rng is not None:
        protected = {"age", "sex_male"}
        droppable = [c for c in allowed if c not in protected and out[c].notna().any()]
        for col in droppable:
            drop_mask = rng.random(len(out)) < intra_drop_prob
            out.loc[drop_mask, col] = np.nan

    return out


def build_availability_augmented_training(
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Replicates every training patient across all four clinical availability regimes."""
    rng = np.random.default_rng(seed)
    x_parts, y_parts = [], []
    regimes = ["A", "A+CBC", "A+B", "A+B+C"]

    for reg in regimes:
        drop_p = 0.08 if reg != "A" else 0.05
        x_masked = apply_availability_mask(df_train, regime=reg, intra_drop_prob=drop_p, rng=rng)
        x_parts.append(x_masked)
        y_parts.append(y_train.copy())

    X_aug = pd.concat(x_parts, axis=0, ignore_index=True)
    y_aug = np.concatenate(y_parts, axis=0)
    perm = rng.permutation(len(y_aug))
    return X_aug.iloc[perm].reset_index(drop=True), y_aug[perm]


def _compute_mild_class_weights(y: np.ndarray, power: float = 0.35) -> np.ndarray:
    """Damped inverse-frequency weights to lift minority Asthma/ACO sensitivity."""
    counts = np.bincount(y, minlength=len(TIER1_CLASSES)).astype(np.float64)
    total = float(len(y))
    n_cls = float(len(TIER1_CLASSES))
    cls_w = (total / (n_cls * np.maximum(counts, 1.0))) ** power
    cls_w = cls_w / np.mean(cls_w)
    return cls_w[y]


class Tier1ClinicalTriageEngine:
    """
    Zero-imaging Primary Care / OPD Triage Ensemble (CatBoost + LightGBM)
    with native NaN routing and cached 5-Domain Grouped Interventional TreeSHAP.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_names: List[str] = list(ALL_TIER1_FEATURES)
        self.active_features: List[str] = []
        self.catboost_model: Optional[CatBoostClassifier] = None
        self.lgb_model: Optional[lgb.LGBMClassifier] = None
        self.shap_background: Optional[pd.DataFrame] = None
        self._shap_explainer = None

    def __getstate__(self):
        # Never pickle the cached SHAP explainer into joblib checkpoints
        state = self.__dict__.copy()
        state["_shap_explainer"] = None
        return state

    def fit(
        self,
        df_train: pd.DataFrame,
        y_train: np.ndarray,
        df_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "Tier1ClinicalTriageEngine":
        X_aug, y_aug = build_availability_augmented_training(df_train, y_train, seed=self.random_state)
        w_aug = _compute_mild_class_weights(y_aug, power=0.35)

        self.active_features = [c for c in self.feature_names if X_aug[c].notna().any()]
        X_tr = X_aug[self.active_features]

        eval_set_lgb = None
        eval_set_cb = None
        if df_val is not None and y_val is not None:
            X_val_aug, y_val_aug = build_availability_augmented_training(
                df_val, y_val, seed=self.random_state + 1
            )
            X_v = X_val_aug[self.active_features]
            eval_set_lgb = [(X_v, y_val_aug)]
            eval_set_cb = (X_v, y_val_aug)

        # 1. CatBoost with native NaN routing
        self.catboost_model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=950,
            learning_rate=0.045,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=self.random_state,
            allow_writing_files=False,
            verbose=False,
            thread_count=-1,
        )
        if eval_set_cb is not None:
            self.catboost_model.fit(
                X_tr, y_aug, sample_weight=w_aug, eval_set=eval_set_cb,
                early_stopping_rounds=60, verbose=False,
            )
        else:
            self.catboost_model.fit(X_tr, y_aug, sample_weight=w_aug, verbose=False)

        # 2. LightGBM with native MIA NaN routing
        self.lgb_model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(TIER1_CLASSES),
            n_estimators=950,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if eval_set_lgb is not None:
                self.lgb_model.fit(
                    X_tr,
                    y_aug,
                    sample_weight=w_aug,
                    eval_set=eval_set_lgb,
                    callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
                )
            else:
                self.lgb_model.fit(X_tr, y_aug, sample_weight=w_aug)

        bg_n = min(200, len(X_tr))
        self.shap_background = X_tr.sample(n=bg_n, random_state=self.random_state).copy()
        self._shap_explainer = None
        return self

    def predict_raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.catboost_model is not None and self.lgb_model is not None
        X = df[self.active_features]
        p_cb = self.catboost_model.predict_proba(X)
        p_lgb = self.lgb_model.predict_proba(X)
        probs = 0.5 * p_cb + 0.5 * p_lgb
        return np.clip(probs, 1e-7, 1.0)

    def explain_five_domains(
        self,
        df_samples: pd.DataFrame,
        target_class_indices: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        assert self.lgb_model is not None and self.shap_background is not None
        X = df_samples[self.active_features]

        # Patch A: Cache TreeExplainer once per engine instance
        if getattr(self, "_shap_explainer", None) is None:
            try:
                self._shap_explainer = shap.TreeExplainer(
                    self.lgb_model,
                    data=self.shap_background,
                    feature_perturbation="interventional",
                    model_output="raw",
                )
            except Exception:
                self._shap_explainer = shap.TreeExplainer(self.lgb_model)

        try:
            raw_shap = self._shap_explainer.shap_values(X, check_additivity=False)
        except Exception:
            raw_shap = self._shap_explainer.shap_values(X)

        if isinstance(raw_shap, list):
            shap_arr = np.stack(raw_shap, axis=-1)
        else:
            shap_arr = np.asarray(raw_shap)

        if target_class_indices is None:
            probs = self.predict_raw_proba(df_samples)
            target_class_indices = np.argmax(probs, axis=1)

        col_to_pos = {c: i for i, c in enumerate(self.active_features)}
        rows = []
        for i in range(len(X)):
            cls_i = int(target_class_indices[i])
            phi_i = shap_arr[i, :, cls_i]
            domain_scores: Dict[str, float] = {}
            for dom_name, dom_feats in TREATABLE_TRAIT_DOMAINS.items():
                idxs = [col_to_pos[f] for f in dom_feats if f in col_to_pos]
                domain_scores[dom_name] = float(np.sum(phi_i[idxs])) if idxs else 0.0
            rows.append(domain_scores)

        return pd.DataFrame(rows, index=df_samples.index)

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "tier1_ensemble.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> "Tier1ClinicalTriageEngine":
        return joblib.load(path)


def generate_clinical_narrative(
    patient_id: str,
    regime: str,
    pred_class: str,
    pred_prob: float,
    conformal_set: List[str],
    action: str,
    red_flag_reasons: List[str],
    domain_shap: Dict[str, float],
) -> str:
    sorted_domains = sorted(domain_shap.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_drivers = ", ".join(f"{name} ({val:+.2f})" for name, val in sorted_domains[:2])
    set_str = "{" + ", ".join(conformal_set) + "}"

    if action == "a2_CT_Tier2":
        trigger_text = (
            "Guideline red flag: " + "; ".join(red_flag_reasons)
            if red_flag_reasons
            else f"CT-actionable structural/overlap ambiguity ({set_str})"
        )
        rec = "Escalate to Tier 2 3D Chest CT Airway GNN phenotyping."
    elif action == "a1_Spiro_FeNO":
        trigger_text = f"Incomplete workup ({regime}) with plausible set {set_str}"
        rec = "Defer CT; obtain office pre/post-BD spirometry and FeNO confirmation."
    else:
        trigger_text = f"No CT red flags and no unresolved structural ambiguity ({set_str})"
        rec = "Confident non-CT primary care management; chest CT safely avoided."

    return (
        f"[{patient_id} | Tier {regime}] Primary: {pred_class} ({pred_prob*100:.1f}%) | "
        f"Action: {action} | Top Drivers: {top_drivers} | {trigger_text}. {rec}"
    )