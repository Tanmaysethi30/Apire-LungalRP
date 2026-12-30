from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import norm
from sklearn.metrics import log_loss

from src.clinical_schema import (
    IDX_TO_CLASS,
    TIER1_CLASSES,
    evaluate_ct_red_flags,
)

# Tighter miscoverage (alpha = 0.05 -> 95% coverage) on disease classes; 0.10 on Healthy
DEFAULT_CLASS_ALPHAS: Dict[int, float] = {
    0: 0.10,  # Healthy
    1: 0.05,  # COPD
    2: 0.05,  # Asthma
    3: 0.05,  # Asthma+COPD
    4: 0.05,  # Non-Obstructive Mimic
}

# Structural / complex classes where 3D Chest CT provides diagnostic resolution
STRUCTURAL_CT_CLASSES = {1, 3, 4}  # COPD, Asthma+COPD, Non-Obstructive Mimic


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-7, 1.0)
    return np.log(p)


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    n_classes = probs.shape[1]
    y_onehot = np.eye(n_classes)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def classwise_ace(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Class-Wise Adaptive Calibration Error using equal-mass quantile bins."""
    n_classes = probs.shape[1]
    class_errors = []
    for c in range(n_classes):
        p_c = probs[:, c]
        y_c = (y_true == c).astype(float)
        order = np.argsort(p_c)
        p_sorted, y_sorted = p_c[order], y_c[order]
        bins = np.array_split(np.arange(len(p_c)), n_bins)
        err = 0.0
        for b in bins:
            if len(b) == 0:
                continue
            err += (len(b) / len(p_c)) * abs(float(np.mean(p_sorted[b])) - float(np.mean(y_sorted[b])))
        class_errors.append(err)
    return float(np.mean(class_errors))


def spiegelhalter_z_test(y_binary: np.ndarray, p_binary: np.ndarray) -> Tuple[float, float]:
    """Spiegelhalter's Z-test for probability calibration (p > 0.05 = well calibrated)."""
    p = np.clip(p_binary, 1e-6, 1.0 - 1e-6)
    y = y_binary.astype(float)
    num = np.sum((y - p) * (1.0 - 2.0 * p))
    den = np.sqrt(np.sum(((1.0 - 2.0 * p) ** 2) * p * (1.0 - p)))
    if den <= 1e-12:
        return 0.0, 1.0
    z = float(num / den)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return z, p_val


def compute_calibration_audit(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    brier = multiclass_brier_score(y_true, probs)
    ll = float(log_loss(y_true, np.clip(probs, 1e-7, 1.0), labels=list(range(probs.shape[1]))))
    ace = classwise_ace(y_true, probs)
    y_any_disease = (y_true != 0).astype(int)
    p_any_disease = 1.0 - probs[:, 0]
    z_stat, z_pval = spiegelhalter_z_test(y_any_disease, p_any_disease)
    return {
        "brier": round(brier, 4),
        "log_loss": round(ll, 4),
        "classwise_ace": round(ace, 4),
        "spiegelhalter_z": round(z_stat, 3),
        "spiegelhalter_p": round(z_pval, 4),
    }


def _raps_scores_all_classes(
    probs: np.ndarray,
    lam: float = 0.15,
    k_reg: int = 1,
    u_val: float = 0.5,
) -> np.ndarray:
    """
    Regularized Adaptive Prediction Set (RAPS) nonconformity scores for all classes.
    Uses midpoint tie-breaking (u_val=0.5) and regularization (lam=0.15) to keep
    prediction sets compact while preserving finite-sample Mondrian coverage.
    """
    n, k = probs.shape
    scores = np.zeros((n, k), dtype=np.float64)
    order = np.argsort(-probs, axis=1)

    for i in range(n):
        sorted_idx = order[i]
        sorted_p = probs[i, sorted_idx]
        cum_before = 0.0
        for rank_0, cls in enumerate(sorted_idx):
            rank_1 = rank_0 + 1
            reg_pen = lam * max(0, rank_1 - k_reg)
            scores[i, cls] = cum_before + u_val * sorted_p[rank_0] + reg_pen
            cum_before += sorted_p[rank_0]
    return scores


class MaskConditionalConformalGate:
    """
    Fits per-availability-regime Vector Calibration (class-specific scales + biases)
    and Class-Conditional (Mondrian) RAPS quantiles strictly on the held-out
    calibration split, then executes clinically actionable 3-action routing.
    """

    def __init__(
        self,
        class_alphas: Dict[int, float] = None,
        raps_lambda: float = 0.15,
        raps_k_reg: int = 1,
        tau_min_conf: float = 0.70,
        actionable_prob_floor: float = 0.12,
    ):
        self.class_alphas = class_alphas or dict(DEFAULT_CLASS_ALPHAS)
        self.raps_lambda = raps_lambda
        self.raps_k_reg = raps_k_reg
        self.tau_min_conf = tau_min_conf
        self.actionable_prob_floor = actionable_prob_floor
        self.temperatures: Dict[str, float] = {}
        self.vector_params: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.quantiles: Dict[str, Dict[int, float]] = {}

    def fit_regime(self, regime: str, raw_probs_cal: np.ndarray, y_cal: np.ndarray) -> Dict[str, float]:
        """Fits regularized Vector Calibration and Mondrian RAPS quantiles for one regime."""
        logits = _probs_to_logits(raw_probs_cal)
        n_samples, k = logits.shape
        y_int = y_cal.astype(int)

        def _vec_nll(theta: np.ndarray) -> float:
            scales = theta[:k]
            biases = theta[k:]
            cal_logits = logits * scales[None, :] + biases[None, :]
            p = softmax(cal_logits, axis=1)
            nll = -float(np.mean(np.log(np.clip(p[np.arange(n_samples), y_int], 1e-12, 1.0))))
            reg = 5e-4 * float(np.sum((scales - 1.0) ** 2) + np.sum(biases ** 2))
            return nll + reg

        theta0 = np.concatenate([np.ones(k), np.zeros(k)])
        res = minimize(_vec_nll, theta0, method="BFGS")
        scales = np.clip(res.x[:k], 0.2, 5.0)
        biases = res.x[k:]

        self.vector_params[regime] = (scales, biases)
        # Effective mean temperature stored for audit reporting compatibility
        self.temperatures[regime] = float(1.0 / np.mean(scales))

        cal_probs = self.calibrate(regime, raw_probs_cal)
        all_scores = _raps_scores_all_classes(
            cal_probs, lam=self.raps_lambda, k_reg=self.raps_k_reg, u_val=0.5
        )

        # Class-conditional finite-sample Mondrian RAPS quantile q_{1 - alpha_y}^{(y, L)}
        q_map: Dict[int, float] = {}
        for c in range(k):
            idx_c = np.where(y_int == c)[0]
            alpha_c = self.class_alphas[c]
            n_c = len(idx_c)
            if n_c == 0:
                q_map[c] = 1.0
                continue
            s_c = all_scores[idx_c, c]
            q_level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha_c)) / float(n_c))
            q_map[c] = float(np.quantile(s_c, q_level, method="higher"))

        self.quantiles[regime] = q_map
        return compute_calibration_audit(y_int, cal_probs)

    def calibrate(self, regime: str, raw_probs: np.ndarray) -> np.ndarray:
        logits = _probs_to_logits(raw_probs)
        if regime in self.vector_params:
            scales, biases = self.vector_params[regime]
            return softmax(logits * scales[None, :] + biases[None, :], axis=1)
        temp = self.temperatures.get(regime, 1.0)
        return softmax(logits / temp, axis=1)

    def predict_sets_and_route(
        self,
        regime: str,
        raw_probs: np.ndarray,
        df_clinical: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Combines full Mondrian RAPS coverage sets with clinically actionable routing:
          - a2_CT_Tier2: Deterministic GOLD/GINA red flag (Phi_CT = 1), OR at Level C:
            complex Asthma+COPD overlap in actionable set OR unresolved structural
            ambiguity involving COPD/ACO/Mimic below confidence threshold.
          - a1_Spiro_FeNO: Incomplete workup (A / A+CBC / A+B) with non-singleton
            actionable set or p_max < tau_min_conf.
          - a0_NonCT_Diagnosis: Confident non-CT management (safely avoids CT).
        """
        cal_probs = self.calibrate(regime, raw_probs)
        all_scores = _raps_scores_all_classes(
            cal_probs, lam=self.raps_lambda, k_reg=self.raps_k_reg, u_val=0.5
        )
        q_map = self.quantiles[regime]

        records = []
        for i in range(len(df_clinical)):
            p_i = cal_probs[i]
            pred_idx = int(np.argmax(p_i))
            p_max = float(p_i[pred_idx])

            # Full theoretical Mondrian RAPS set (preserves >= 95% coverage guarantee)
            c_indices = [c for c in range(len(TIER1_CLASSES)) if all_scores[i, c] <= q_map[c]]
            if not c_indices:
                c_indices = [pred_idx]
            c_names = [IDX_TO_CLASS[c] for c in c_indices]

            # Clinically actionable subset (filters out <12% tail noise when top class is clear)
            actionable_set = [c for c in c_indices if (c == pred_idx or p_i[c] >= self.actionable_prob_floor)]

            row_dict = df_clinical.iloc[i].to_dict()
            phi_ct, flag_reasons = evaluate_ct_red_flags(row_dict)

            has_aco_overlap = 3 in actionable_set
            structural_in_set = [c for c in actionable_set if c in STRUCTURAL_CT_CLASSES]
            has_structural_ambiguity = (
                len(actionable_set) > 1
                and len(structural_in_set) >= 1
                and p_max < self.tau_min_conf
            )

            if phi_ct:
                action = "a2_CT_Tier2"
            elif regime == "A+B+C":
                if has_aco_overlap or has_structural_ambiguity:
                    action = "a2_CT_Tier2"
                else:
                    action = "a0_NonCT_Diagnosis"
            else:
                if len(actionable_set) > 1 or p_max < self.tau_min_conf:
                    action = "a1_Spiro_FeNO"
                else:
                    action = "a0_NonCT_Diagnosis"

            records.append({
                "pred_idx": pred_idx,
                "pred_class": IDX_TO_CLASS[pred_idx],
                "p_max": p_max,
                "set_size": len(c_indices),
                "actionable_set_size": len(actionable_set),
                "conformal_set_indices": c_indices,
                "conformal_set_names": c_names,
                "phi_ct": int(phi_ct),
                "red_flag_reasons": flag_reasons,
                "action": action,
            })

        return pd.DataFrame(records, index=df_clinical.index)

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "tier1_conformal_gate.joblib"
        joblib.dump(self, path)
        return path


def apply_bayes_prior_shift(
    probs: np.ndarray,
    train_priors: np.ndarray,
    target_priors: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Exact Bayes prior-odds adjustment (Saerens et al. label-shift correction):
      p_target(y | x) ∝ p_train(y | x) * (pi_target(y) / pi_train(y))
    Never modifies model weights; strictly reweights calibrated probabilities for
    a target clinical prevalence setting (e.g. screening camp vs. tertiary OPD).
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    pi_tr = np.clip(np.asarray(train_priors, dtype=np.float64), eps, 1.0)
    pi_tg = np.clip(np.asarray(target_priors, dtype=np.float64), eps, 1.0)
    pi_tr = pi_tr / np.sum(pi_tr)
    pi_tg = pi_tg / np.sum(pi_tg)

    ratio = (pi_tg / pi_tr)[None, :]
    adj = p * ratio
    adj = adj / np.sum(adj, axis=1, keepdims=True)
    return adj


def decision_curve_analysis(
    y_need_ct: np.ndarray,
    escalated_to_ct: np.ndarray,
    thresholds: List[float] = None,
) -> pd.DataFrame:
    """Computes Decision Curve Analysis (Net Benefit & Net CTs Avoided per 100 patients)."""
    if thresholds is None:
        thresholds = [0.05, 0.10, 0.15, 0.20, 0.25]

    n = float(len(y_need_ct))
    prev = float(np.mean(y_need_ct))
    tp = float(np.sum((y_need_ct == 1) & (escalated_to_ct == 1)))
    fp = float(np.sum((y_need_ct == 0) & (escalated_to_ct == 1)))
    sens = tp / max(1.0, float(np.sum(y_need_ct == 1)))
    spec = float(np.sum((y_need_ct == 0) & (escalated_to_ct == 0))) / max(1.0, float(np.sum(y_need_ct == 0)))
    raw_ct_reduction_pct = (1.0 - float(np.mean(escalated_to_ct))) * 100.0

    rows = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prev - (1.0 - prev) * odds
        net_cts_avoided_100 = ((nb_model - nb_all) / odds) * 100.0
        rows.append({
            "threshold_pt": pt,
            "prevalence": round(prev, 4),
            "gate_sensitivity": round(sens, 4),
            "gate_specificity": round(spec, 4),
            "raw_ct_avoided_pct": round(raw_ct_reduction_pct, 2),
            "nb_gate": round(nb_model, 4),
            "nb_ct_all": round(nb_all, 4),
            "net_cts_avoided_per_100": round(net_cts_avoided_100, 1),
        })
    return pd.DataFrame(rows)