"""Typed view over the Flower run config (``[tool.flwr.app.config]``).

Every field maps 1:1 to a key in ``pyproject.toml`` 
The whole experiment is reproducible from a single ``flwr run --run-config`` string.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class KFFLConfig:
    """Run configuration for KFFL / FedAvg."""

    # algorithm
    algorithm: str

    # data (App. B.2 / B.3)
    dataset: str
    sensitive_attribute: str
    partition: str
    non_iid_majority: float
    non_iid_mode: str
    exclude_sensitive_from_features: bool
    dataset_options: str
    val_fraction: float

    # model / task (App. B.4)
    model: str
    task: str
    model_init: str

    # optimisation (App. B.1)
    num_server_rounds: int
    local_epochs: int
    batch_size: int
    local_lr: float
    local_optimizer: str
    alpha: float
    prox_mu_raw: float
    aggregation: str

    # fairness regulariser
    fairness_lambda: float
    rfm_dim: int
    rfm_kind: str
    kernel_gamma_s: float
    kernel_gamma_f: float
    rfm_resample: str
    fairness_output: str
    sensitive_encoding: str
    khsic_conditioning: str
    khsic_stratum_weights: str
    fairness_regularizer: str
    cdf_tau: float
    cdf_bandwidth: float
    cdf_beta: float
    cdf_num_thresholds: int
    cdf_label_weights: str
    rmi_conditioning: str
    rmi_label_weights: str
    rmi_group_weighting: str
    rmi_score_features: str
    rmig_alpha: float
    rmig_sensitive_kernel: str
    rmig_sensitive_dim: int
    rmig_joint: str
    rmig_joint_dim: int
    rmig_conditioning: str
    rmig_label_weights: str
    cs_conditioning: str
    cs_label_weights: str
    cs_offset: float
    qmi_kind: str
    qmi_alpha: float
    qmi_features: str
    qmi_grid_size: int
    qmi_grid_step: float
    qmi_depolarize: float
    qmi_conditioning: str
    qmi_label_weights: str

    # fidelity switches
    psi_normalization: str
    omega_variant: str
    fairness_step_size_raw: float

    # misc
    seed: int
    results_path: str
    save_model_path: str

    # -- derived ------------------------------------------------------------

    @property
    def prox_mu(self) -> float:
        """Coefficient of the proximal term in Algorithm 1, line 5.

        A negative ``prox-mu`` selects the literal coupling of Algorithm 1,
        ``1/(2*alpha)``; ``prox-mu = 0`` disables the proximal term entirely
        (a plain FedAvg-style local solver).  See the README for why the
        literal coupling cannot reproduce the paper's own accuracies.
        """
        return self.prox_mu_raw if self.prox_mu_raw >= 0.0 else 1.0 / (2.0 * self.alpha)

    @property
    def fairness_step_size(self) -> float:
        """Step size on the fairness gradient, ``alpha`` in Algorithm 1 line 3.

        Algorithm 3 line 14 drops it (``w_{t+1/2} <- w_t - sum_i g^i``); we keep
        it, and allow it to be decoupled from the proximal ``alpha``.
        """
        return (
            self.fairness_step_size_raw
            if self.fairness_step_size_raw >= 0.0
            else self.alpha
        )

    @property
    def uses_fairness(self) -> bool:
        return self.algorithm == "kffl"

    @classmethod
    def from_run_config(cls, run_config: Mapping[str, Any]) -> "KFFLConfig":
        g = run_config.__getitem__
        return cls(
            algorithm=str(g("algorithm")),
            dataset=str(g("dataset")),
            sensitive_attribute=str(g("sensitive-attribute")),
            partition=str(g("partition")),
            non_iid_majority=float(g("non-iid-majority")),
            non_iid_mode=str(g("non-iid-mode")),
            exclude_sensitive_from_features=bool(g("exclude-sensitive-from-features")),
            dataset_options=str(run_config.get("dataset-options", "")),
            val_fraction=float(run_config.get("val-fraction", 0.0)),
            model=str(g("model")),
            task=str(g("task")),
            model_init=str(run_config.get("model-init", "default")),
            num_server_rounds=int(g("num-server-rounds")),
            local_epochs=int(g("local-epochs")),
            batch_size=int(g("batch-size")),
            local_lr=float(g("local-lr")),
            local_optimizer=str(g("local-optimizer")),
            alpha=float(g("alpha")),
            prox_mu_raw=float(g("prox-mu")),
            aggregation=str(g("aggregation")),
            fairness_lambda=float(g("fairness-lambda")),
            rfm_dim=int(g("rfm-dim")),
            rfm_kind=str(g("rfm-kind")),
            kernel_gamma_s=float(g("kernel-gamma-s")),
            kernel_gamma_f=float(g("kernel-gamma-f")),
            rfm_resample=str(g("rfm-resample")),
            fairness_output=str(g("fairness-output")),
            sensitive_encoding=str(g("sensitive-encoding")),
            khsic_conditioning=str(run_config.get("khsic-conditioning", "none")),
            khsic_stratum_weights=str(
                run_config.get("khsic-stratum-weights", "prevalence")
            ),
            fairness_regularizer=str(run_config.get("fairness-regularizer", "khsic")),
            cdf_tau=float(run_config.get("cdf-tau", 0.5)),
            cdf_bandwidth=float(run_config.get("cdf-bandwidth", 0.05)),
            cdf_beta=float(run_config.get("cdf-beta", 0.0)),
            cdf_num_thresholds=int(run_config.get("cdf-num-thresholds", 0)),
            cdf_label_weights=str(run_config.get("cdf-label-weights", "uniform")),
            rmi_conditioning=str(run_config.get("rmi-conditioning", "label")),
            rmi_label_weights=str(run_config.get("rmi-label-weights", "uniform")),
            rmi_group_weighting=str(run_config.get("rmi-group-weighting", "balanced")),
            rmi_score_features=str(run_config.get("rmi-score-features", "plain")),
            rmig_alpha=float(run_config.get("rmig-alpha", 2.0)),
            rmig_sensitive_kernel=str(run_config.get("rmig-sensitive-kernel", "equality")),
            rmig_sensitive_dim=int(run_config.get("rmig-sensitive-dim", 10)),
            rmig_joint=str(run_config.get("rmig-joint", "tensor")),
            rmig_joint_dim=int(run_config.get("rmig-joint-dim", 200)),
            rmig_conditioning=str(run_config.get("rmig-conditioning", "none")),
            rmig_label_weights=str(run_config.get("rmig-label-weights", "uniform")),
            cs_conditioning=str(run_config.get("cs-conditioning", "none")),
            cs_label_weights=str(run_config.get("cs-label-weights", "uniform")),
            cs_offset=float(run_config.get("cs-offset", 1.0)),
            qmi_kind=str(run_config.get("qmi-kind", "sandwiched")),
            qmi_alpha=float(run_config.get("qmi-alpha", 2.0)),
            qmi_features=str(run_config.get("qmi-features", "rff")),
            qmi_grid_size=int(run_config.get("qmi-grid-size", 50)),
            qmi_grid_step=float(run_config.get("qmi-grid-step", 0.1)),
            qmi_depolarize=float(run_config.get("qmi-depolarize", 0.0)),
            qmi_conditioning=str(run_config.get("qmi-conditioning", "none")),
            qmi_label_weights=str(run_config.get("qmi-label-weights", "uniform")),
            psi_normalization=str(g("psi-normalization")),
            omega_variant=str(g("omega-variant")),
            fairness_step_size_raw=float(g("fairness-step-size")),
            seed=int(g("seed")),
            results_path=str(g("results-path")),
            save_model_path=str(run_config.get("save-model-path", "")),
        )
