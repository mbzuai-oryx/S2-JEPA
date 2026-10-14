"""S2-JEPA: sparsity pacing and magnitude correction for Rectified LpJEPA.

Training starts with a dense warm-up. After it, two feedback controllers use
signals measured in the current run:

* Sparsity pacing lowers the target mean ``mu`` in small steps, guided by the
  largest Hessian eigenvalue of the training loss (loss curvature).
* Magnitude correction scales the learning rate of the encoder and projector
  from the measured representation density, so that parameter movement keeps
  pace as the code becomes sparser.

Two eligibility checks keep magnitude correction active only when the
optimizer leaves a movement shortfall. The method is registered as
``ar_jepa`` so that saved checkpoints and configurations keep loading.
"""

import copy
import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import mpmath as mp
import numpy as np
import omegaconf
import torch

from solo.losses.rectified_lpjepa import (
    choose_sigma_for_unit_var,
    determine_sigma_for_lp_dist,
    rectified_lp_jepa_loss,
)
from solo.methods.rectified_lpjepa import RectifiedLpJEPA
from solo.utils.misc import omegaconf_select

# Seed for the fixed curvature batch, projection vectors, target draw, and
# power-iteration start vector, so the same function is measured every epoch.
CURVATURE_SEED = 20260803

# Damped update of the update scale (paper: beta, per-epoch change, floor).
SCALE_DAMPING = 0.7
SCALE_STEP_RANGE = (0.5, 2.0)
SCALE_FLOOR = 0.1


def expected_l0_fraction(mu: float, sigma: float, p: float) -> float:
    """Expected fraction of nonzero coordinates under RGN_p(mu, sigma).

    E[||z||_0] / d = Phi_{GN_p(0,1)}(mu / sigma)
                   = 0.5 * (1 + sgn(u) * P(1/p, |u|^p / p)),
    where P is the regularized lower incomplete gamma function and u = mu / sigma.
    """
    u = mu / sigma
    if u == 0.0:
        return 0.5
    t = (abs(u) ** p) / p
    reg_lower = float(mp.gammainc(1.0 / p, 0, t, regularized=True))
    return 0.5 * (1.0 + math.copysign(1.0, u) * reg_lower)


def _ols_slope(points: List[Tuple[float, float]]) -> Optional[float]:
    """Least-squares slope of y on x, or None for a degenerate x spread."""
    n = len(points)
    xbar = sum(x for x, _ in points) / n
    ybar = sum(y for _, y in points) / n
    den = sum((x - xbar) ** 2 for x, _ in points)
    if den <= 0.0:
        return None
    return sum((x - xbar) * (y - ybar) for x, y in points) / den


class S2JEPAController:
    """State and update rules of the two S2-JEPA controllers.

    The class holds no tensors and performs no communication, so every rule
    can be tested on its own. ``S2JEPA`` feeds it one set of measurements per
    epoch and applies the resulting target mean and update scale.
    """

    ACTIONS = {"warmup": 0, "skip": 1, "hold": 2, "step": 3, "fast_step": 4}

    def __init__(
        self,
        mu_init: float,
        mu_min: float = -2.5,
        warmup_epochs: int = 10,
        update_interval: int = 1,
        step: float = 0.025,
        fast_step: float = 0.05,
        slope_window: int = 5,
        fast_slope: float = -0.02,
        spike_multiplier: float = 2.0,
        spike_window: int = 10,
        density_ema_window: int = 5,
        ramp_step: float = 1.05,
        ramp_max: float = 6.0,
        ramp_slope_window: int = 5,
        ramp_slope_max: float = 0.0,
        min_delivery: float = 0.9,
        min_saturated_share: float = 0.95,
        delivery_epochs: Tuple[int, int] = (11, 14),
        max_delivery: float = 0.948,
        movement_slope_epochs: Tuple[int, int] = (8, 18),
        max_movement_slope: float = -0.005,
    ):
        assert mu_min <= mu_init, f"mu_init={mu_init} is below mu_min={mu_min}"
        assert ramp_step >= 1.0 and ramp_max >= 1.0, (ramp_step, ramp_max)
        assert density_ema_window >= 1, density_ema_window
        assert 0.0 <= min_saturated_share <= 1.0, min_saturated_share
        assert delivery_epochs[0] <= delivery_epochs[1], delivery_epochs
        assert movement_slope_epochs[0] <= movement_slope_epochs[1], movement_slope_epochs

        self.mu_min = float(mu_min)
        self.warmup_epochs = int(warmup_epochs)
        self.update_interval = int(update_interval)
        self.step = float(step)
        self.fast_step = float(fast_step)
        self.slope_window = int(slope_window)
        self.fast_slope = float(fast_slope)
        self.spike_multiplier = float(spike_multiplier)
        self.spike_window = int(spike_window)
        self.density_ema_window = int(density_ema_window)
        self.ramp_step = float(ramp_step)
        self.ramp_max = float(ramp_max)
        self.ramp_slope_window = int(ramp_slope_window)
        self.ramp_slope_max = float(ramp_slope_max)
        self.min_delivery = float(min_delivery)
        self.min_saturated_share = float(min_saturated_share)
        self.delivery_epochs = (int(delivery_epochs[0]), int(delivery_epochs[1]))
        self.max_delivery = float(max_delivery)
        self.movement_slope_epochs = (
            int(movement_slope_epochs[0]),
            int(movement_slope_epochs[1]),
        )
        self.max_movement_slope = float(max_movement_slope)

        # sparsity pacing
        self.mu = float(mu_init)
        self.lam_history: List[float] = []
        self.epochs_since_update = 0
        self.records: List[Dict[str, Any]] = []
        # magnitude correction
        self.ramp = 1.0
        self.target: Optional[float] = None
        self.magnitude_records: List[Dict[str, Any]] = []
        self.f_ref: Optional[float] = None
        self.density_ema: Optional[float] = None
        self.warmup_densities: List[float] = []
        # first eligibility check: saturation of layerwise update scaling
        self.saturated_shares: List[float] = []
        self.saturation_passed: Optional[bool] = None
        self.saturated_mean: Optional[float] = None
        # second eligibility check: movement shortfall
        self.movement_history: List[Tuple[int, float]] = []
        self.movement_check: Optional[Dict[str, Any]] = None
        self.movement_check_holds: List[int] = []

    # ------------------------------------------------------------------
    # Sparsity pacing
    # ------------------------------------------------------------------
    def log_curvature_slope(self, window: int) -> Optional[float]:
        """Slope of log(lambda_max) over the last ``window`` epochs.

        None until the window is full or if any value is non-positive.
        """
        values = self.lam_history[-window:]
        if len(values) < window or any(v <= 0.0 for v in values):
            return None
        return _ols_slope([(float(i), math.log(v)) for i, v in enumerate(values)])

    def curvature_noise(self) -> Optional[float]:
        """Standard deviation of recent log(lambda_max) changes.

        The newest change is excluded, so a spike cannot raise the threshold
        it is tested against.
        """
        values = self.lam_history[:-1][-(self.spike_window + 1):]
        if len(values) < 3 or any(v <= 0.0 for v in values):
            return None
        prior = [math.log(b) - math.log(a) for a, b in zip(values[:-1], values[1:])]
        mean = sum(prior) / len(prior)
        var = sum((d - mean) ** 2 for d in prior) / (len(prior) - 1)
        return math.sqrt(var)

    def observe_curvature(self, epoch: int, lam: float) -> Dict[str, Any]:
        """Update the target mean from one curvature measurement."""
        prev_lam = self.lam_history[-1] if self.lam_history else None
        self.lam_history.append(float(lam))
        slope = self.log_curvature_slope(self.slope_window)
        noise = self.curvature_noise()

        if epoch < self.warmup_epochs:
            action = "warmup"
        else:
            self.epochs_since_update += 1
            if self.epochs_since_update < self.update_interval:
                action = "skip"
            else:
                self.epochs_since_update = 0
                spike = (
                    prev_lam is not None
                    and noise is not None
                    and lam > 0.0
                    and abs(math.log(lam) - math.log(prev_lam)) > self.spike_multiplier * noise
                )
                if spike:
                    action = "hold"
                elif slope is not None and slope < self.fast_slope:
                    self.mu -= self.fast_step
                    action = "fast_step"
                else:
                    self.mu -= self.step
                    action = "step"
                self.mu = float(max(self.mu, self.mu_min))

        record = {
            "epoch": int(epoch),
            "lambda_max": float(lam),
            "slope": slope,
            "noise": noise,
            "action": action,
            "mu": self.mu,
        }
        self.records.append(record)
        return record

    # ------------------------------------------------------------------
    # Magnitude correction
    # ------------------------------------------------------------------
    def observe_density(self, epoch: int, active_fraction: float) -> None:
        """Update the warm-up reference density and the density EMA."""
        f = float(active_fraction)
        assert 0.0 < f <= 1.0, f"active fraction out of range: {f}"
        if int(epoch) < self.warmup_epochs:
            self.warmup_densities.append(f)
            self.f_ref = sum(self.warmup_densities) / len(self.warmup_densities)
        alpha = 2.0 / (self.density_ema_window + 1.0)
        self.density_ema = (
            f if self.density_ema is None else (1.0 - alpha) * self.density_ema + alpha * f
        )

    def density_correction(self) -> float:
        """Square-root density factor ``m* = sqrt(f_ref / f_t)``."""
        assert self.f_ref is not None and self.density_ema is not None, (
            "magnitude correction needs the warm-up density before its first update"
        )
        assert self.density_ema > 0.0, self.density_ema
        return math.sqrt(self.f_ref / self.density_ema)

    def update_target(
        self,
        epoch: int,
        natural_path: float,
        m_star: float,
        delivery: Optional[float],
    ) -> Dict[str, Any]:
        """Set the next epoch's movement target.

        The ramp grows while curvature is flat or falling, the current epoch
        held no curvature spike, and the previous target was mostly reached.
        It never decreases.
        """
        slope = self.log_curvature_slope(self.ramp_slope_window)
        spike_hold = bool(
            self.records
            and self.records[-1].get("epoch") == int(epoch)
            and self.records[-1].get("action") == "hold"
        )
        if (
            slope is not None
            and slope <= self.ramp_slope_max
            and delivery is not None
            and delivery >= self.min_delivery
            and not spike_hold
        ):
            self.ramp = min(self.ramp * self.ramp_step, self.ramp_max)
        target = float(m_star) * float(natural_path) * self.ramp
        self.target = target
        record = {
            "epoch": int(epoch),
            "natural_path": float(natural_path),
            "m_star": float(m_star),
            "ramp": self.ramp,
            "target": target,
            "applied_scale": None,
            "delivery": None if delivery is None else float(delivery),
            "f_ref": self.f_ref,
            "density_ema": self.density_ema,
        }
        self.magnitude_records.append(record)
        return record

    # ------------------------------------------------------------------
    # Eligibility checks
    # ------------------------------------------------------------------
    def record_saturation(self, epoch: int, saturated_share: Optional[float]) -> None:
        """Record one warm-up epoch's share of saturated layerwise updates.

        Optimizers without layerwise scaling report None, which records
        nothing, so they fail the first check.
        """
        if (
            saturated_share is None
            or int(epoch) >= self.warmup_epochs
            or self.saturation_passed is not None
        ):
            return
        self.saturated_shares.append(float(saturated_share))

    def decide_saturation(self) -> Tuple[bool, Optional[float]]:
        """First check: warm-up mean saturated share >= the minimum."""
        if not self.saturated_shares:
            return False, None
        mean = sum(self.saturated_shares) / len(self.saturated_shares)
        return bool(mean >= self.min_saturated_share), float(mean)

    def apply_saturation(self, passed: bool, saturated_mean: Optional[float]) -> None:
        self.saturation_passed = bool(passed)
        self.saturated_mean = None if saturated_mean is None else float(saturated_mean)

    def record_movement(self, epoch: int, path: float) -> None:
        """Record one epoch's parameter movement for the second check."""
        e, v = int(epoch), float(path)
        if self.movement_history and self.movement_history[-1][0] == e:
            self.movement_history[-1] = (e, v)
        else:
            self.movement_history.append((e, v))

    def movement_stats(self) -> Tuple[Optional[float], Optional[float]]:
        """Mean delivery and slope of log movement over their windows.

        Returns None for a quantity with too few points (fewer than two
        deliveries, or fewer than three movement values).
        """
        lo, hi = self.delivery_epochs
        deliveries = [
            r["delivery"]
            for r in self.magnitude_records
            if r.get("delivery") is not None and lo <= r["epoch"] <= hi
        ]
        mean_delivery = sum(deliveries) / len(deliveries) if len(deliveries) >= 2 else None
        lo, hi = self.movement_slope_epochs
        points = [
            (float(e), math.log(p))
            for e, p in self.movement_history
            if p > 0.0 and lo <= e <= hi
        ]
        slope = _ols_slope(points) if len(points) >= 3 else None
        return mean_delivery, slope

    def movement_verdict(self, mean_delivery: float, slope: float) -> str:
        """Second check: keep the correction only while movement falls short."""
        if mean_delivery > self.max_delivery or slope > self.max_movement_slope:
            return "stop"
        return "keep"

    def apply_movement_check(
        self,
        epoch: int,
        mean_delivery: Optional[float],
        slope: Optional[float],
        verdict: str,
    ) -> None:
        """Store the second check. 'hold' retries at the next epoch."""
        assert verdict in ("keep", "stop", "hold"), verdict
        if verdict == "hold":
            self.movement_check_holds.append(int(epoch))
            return
        self.movement_check = {
            "mean_delivery": None if mean_delivery is None else float(mean_delivery),
            "movement_slope": None if slope is None else float(slope),
            "verdict": verdict,
            "epoch": int(epoch),
        }

    @property
    def correction_stopped(self) -> bool:
        return self.movement_check is not None and self.movement_check["verdict"] == "stop"

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    _STATE_KEYS = (
        "mu", "lam_history", "epochs_since_update", "records", "ramp", "target",
        "magnitude_records", "f_ref", "density_ema", "warmup_densities",
        "saturated_shares", "saturation_passed", "saturated_mean",
        "movement_history", "movement_check", "movement_check_holds",
    )

    def state_dict(self) -> Dict[str, Any]:
        return {key: copy.deepcopy(getattr(self, key)) for key in self._STATE_KEYS}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for key in self._STATE_KEYS:
            setattr(self, key, copy.deepcopy(state[key]))
        self.movement_history = [tuple(x) for x in self.movement_history]


class S2JEPA(RectifiedLpJEPA):
    def __init__(self, cfg: omegaconf.DictConfig):
        """Rectified LpJEPA trained with S2-JEPA sparsity pacing and magnitude correction.

        Settings live under ``method_kwargs.s2jepa`` (see the released configs).
        """
        super().__init__(cfg)

        sk = cfg.method_kwargs.s2jepa
        self.curvature_power_iters: int = int(sk.curvature.power_iterations)
        self.curvature_batch_size: int = int(sk.curvature.batch_size)
        self.curvature_batch_seed: int = int(sk.curvature.batch_seed)
        self.magnitude_enabled: bool = bool(sk.magnitude.enabled)
        self.max_scale: float = float(sk.magnitude.max_scale)
        assert self.max_scale >= 1.0, self.max_scale
        self.eligibility_enabled: bool = bool(sk.eligibility.enabled)
        self.decision_epoch: int = int(sk.eligibility.decision_epoch)
        assert self.decision_epoch >= 0, self.decision_epoch
        if self.magnitude_enabled:
            assert int(sk.warmup_epochs) >= 1, (
                "magnitude correction needs a dense warm-up to measure the reference density"
            )

        # Per-epoch accumulators. The base training_step adds each batch's
        # active fraction when _measure_batch_l0 is set.
        self._measure_batch_l0: bool = self.magnitude_enabled
        self._batch_l0_sum = 0.0
        self._batch_l0_n = 0
        self._path_len = 0.0
        self._path_steps = 0
        self._saturated_hits = 0
        self._saturated_total = 0
        self._update_scale = 1.0

        # Curvature measurement state. The scratch copy is a plain tuple, so it
        # is not registered as a submodule and stays out of checkpoints.
        self._curvature_scratch = None
        self._curvature_batch = None
        self._curvature_pv = None

        self.controller = S2JEPAController(
            mu_init=self.mean_shift_value,
            mu_min=sk.mu_min,
            warmup_epochs=sk.warmup_epochs,
            update_interval=sk.update_interval,
            step=sk.pacing.step,
            fast_step=sk.pacing.fast_step,
            slope_window=sk.pacing.slope_window,
            fast_slope=sk.pacing.fast_slope,
            spike_multiplier=sk.pacing.spike_multiplier,
            spike_window=sk.pacing.spike_window,
            density_ema_window=sk.magnitude.density_ema_window,
            ramp_step=sk.magnitude.ramp_step,
            ramp_max=sk.magnitude.ramp_max,
            ramp_slope_window=sk.magnitude.ramp_slope_window,
            ramp_slope_max=sk.magnitude.ramp_slope_max,
            min_delivery=sk.magnitude.min_delivery,
            min_saturated_share=sk.eligibility.min_saturated_share,
            delivery_epochs=tuple(sk.eligibility.delivery_epochs),
            max_delivery=sk.eligibility.max_delivery,
            movement_slope_epochs=tuple(sk.eligibility.movement_slope_epochs),
            max_movement_slope=sk.eligibility.max_movement_slope,
        )

    @staticmethod
    def add_and_assert_specific_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
        cfg = super(S2JEPA, S2JEPA).add_and_assert_specific_cfg(cfg)

        defaults = {
            "warmup_epochs": 10,
            "mu_min": -2.5,
            "update_interval": 1,
            "pacing.step": 0.025,
            "pacing.fast_step": 0.05,
            "pacing.slope_window": 5,
            "pacing.fast_slope": -0.02,
            "pacing.spike_multiplier": 2.0,
            "pacing.spike_window": 10,
            "curvature.power_iterations": 5,
            "curvature.batch_size": 64,
            "curvature.batch_seed": 0,
            "magnitude.enabled": True,
            "magnitude.max_scale": 10.0,
            "magnitude.density_ema_window": 5,
            "magnitude.ramp_step": 1.05,
            "magnitude.ramp_max": 6.0,
            "magnitude.ramp_slope_window": 5,
            "magnitude.ramp_slope_max": 0.0,
            "magnitude.min_delivery": 0.9,
            "eligibility.enabled": True,
            "eligibility.min_saturated_share": 0.95,
            "eligibility.decision_epoch": 18,
            "eligibility.delivery_epochs": [11, 14],
            "eligibility.max_delivery": 0.948,
            "eligibility.movement_slope_epochs": [8, 18],
            "eligibility.max_movement_slope": -0.005,
        }
        root = "method_kwargs.s2jepa"
        for key, value in defaults.items():
            omegaconf.OmegaConf.update(
                cfg, f"{root}.{key}", omegaconf_select(cfg, f"{root}.{key}", value)
            )
        return cfg

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        if self._curvature_batch is None:
            self._capture_curvature_batch()
        loss = super().training_step(batch, batch_idx)
        if self.global_step % self.logging_interval == 0:
            self.log("train_mean_shift_value", self.mean_shift_value, sync_dist=False)
        return loss

    @staticmethod
    def _is_core_group(group: Dict[str, Any]) -> bool:
        """Encoder and projector parameter groups (not the online probes)."""
        name = group.get("name", "") or ""
        return not ("classifier" in name or "probe" in name)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        """Apply the update scale to the encoder and projector and measure movement.

        The scale multiplies the learning rate only for this step and is then
        removed, so the scheduler is unaffected. Under LARS the learning rate
        multiplies the update in both the capped and the trust-ratio regime.
        """
        scale = self._current_update_scale()
        snapshot = None
        if self.magnitude_enabled:
            with torch.no_grad():
                snapshot = [
                    (p, p.detach().clone())
                    for g in optimizer.param_groups
                    if self._is_core_group(g)
                    for p in g["params"]
                    if p.requires_grad
                ]
        if scale != 1.0:
            for g in optimizer.param_groups:
                if self._is_core_group(g):
                    g["lr"] = g["lr"] * scale
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        if scale != 1.0:
            for g in optimizer.param_groups:
                if self._is_core_group(g):
                    g["lr"] = g["lr"] / scale
        if snapshot is not None:
            with torch.no_grad():
                sq = 0.0
                for p, old in snapshot:
                    sq += (p.detach() - old).pow(2).sum().item()
            self._path_len += math.sqrt(sq)
            self._path_steps += 1
        # LARS reports how many tensors hit the layerwise learning-rate cap.
        raw_opt = getattr(optimizer, "optimizer", optimizer)
        counts = getattr(raw_opt, "last_clip_counts", None)
        if counts is not None:
            self._saturated_hits += int(counts[0])
            self._saturated_total += int(counts[1])

    def on_train_epoch_end(self):
        epoch = int(self.current_epoch)
        epoch_density = None
        if self._measure_batch_l0 and self._batch_l0_n > 0:
            epoch_density = self._batch_l0_sum / self._batch_l0_n
            self._batch_l0_sum, self._batch_l0_n = 0.0, 0

        achieved = None  # parameter movement in this epoch
        scale_applied = None  # the update scale that produced it
        if self.magnitude_enabled and self._path_steps > 0:
            path = float(self._path_len)
            self.log("s2jepa/update_path", path, sync_dist=False)
            if path > 0:
                achieved = path
                scale_applied = float(self._current_update_scale())
                if (
                    self.eligibility_enabled
                    and self.controller.movement_check is None
                    and self.controller.saturation_passed is not False
                ):
                    self.controller.record_movement(epoch, path)
            self._path_len, self._path_steps = 0.0, 0
        if self.magnitude_enabled:
            self.log("s2jepa/update_scale", float(self._current_update_scale()), sync_dist=False)

        saturated_share = None
        if self._saturated_total > 0:
            saturated_share = float(self._saturated_hits) / float(self._saturated_total)
            self.log("s2jepa/saturated_share", saturated_share, sync_dist=False)
            self._saturated_hits, self._saturated_total = 0, 0
        if (
            self.magnitude_enabled
            and self.eligibility_enabled
            and self.controller.saturation_passed is None
        ):
            self.controller.record_saturation(epoch, saturated_share)

        lam = self._estimate_lambda_max()
        if lam is not None and math.isfinite(lam):
            self.log("s2jepa/lambda_max", float(lam), sync_dist=False)

        record = self._pacing_step(lam)
        if record is not None and achieved is not None:
            if (
                self.eligibility_enabled
                and self.controller.saturation_passed is None
                and epoch >= self.controller.warmup_epochs
            ):
                self._saturation_check_step()
            if self._correction_active():
                self._magnitude_step(achieved, scale_applied, epoch_density)
                if (
                    self.eligibility_enabled
                    and self.controller.movement_check is None
                    and epoch >= self.decision_epoch
                ):
                    self._movement_check_step(epoch)
            else:
                # Correction inactive (warm-up, failed first check, or stopped
                # by the second check): keep measuring density only.
                self._observe_density_step(epoch_density)
        super().on_train_epoch_end()

    # ------------------------------------------------------------------
    # Sparsity pacing
    # ------------------------------------------------------------------
    def _refresh_sigma(self):
        """Recompute the target scale after ``mu`` changes."""
        if self.mode_of_sigma == "sigma_GN":
            self.chosen_sigma = determine_sigma_for_lp_dist(self.lp_norm_parameter)
        elif self.mode_of_sigma == "sigma_RGN":
            self.chosen_sigma = choose_sigma_for_unit_var(self.lp_norm_parameter, self.mean_shift_value)
        else:
            raise ValueError(f"Invalid mode of sigma: {self.mode_of_sigma}")

    def _pacing_step(self, lam: Optional[float]) -> Optional[Dict[str, Any]]:
        """Update the target mean from this epoch's curvature (rank 0 decides)."""
        lam = float("nan") if lam is None or not math.isfinite(lam) else float(lam)
        lam = self._broadcast([lam])[0]
        if not math.isfinite(lam):
            print("[s2jepa] no curvature estimate this epoch; mu held")
            return None
        record = self.controller.observe_curvature(int(self.current_epoch), lam)
        if record["mu"] != self.mean_shift_value:
            self.mean_shift_value = record["mu"]
            self._refresh_sigma()
        metrics = {
            "s2jepa/mu": self.mean_shift_value,
            "s2jepa/sigma": self.chosen_sigma,
            "s2jepa/expected_active_fraction": expected_l0_fraction(
                self.mean_shift_value, self.chosen_sigma, self.lp_norm_parameter
            ),
            "s2jepa/pacing_action": float(S2JEPAController.ACTIONS[record["action"]]),
        }
        if record["slope"] is not None:
            metrics["s2jepa/curvature_slope"] = record["slope"]
        if record["noise"] is not None:
            metrics["s2jepa/curvature_noise"] = record["noise"]
        self.log_dict(metrics, sync_dist=False)
        self._save_history()
        return record

    # ------------------------------------------------------------------
    # Magnitude correction
    # ------------------------------------------------------------------
    def _correction_active(self) -> bool:
        """Whether magnitude correction acts in this epoch."""
        if not self.magnitude_enabled:
            return False
        if self.eligibility_enabled:
            if self.controller.correction_stopped:
                return False
            if self.controller.saturation_passed is not True:
                return False
        return True

    def _current_update_scale(self) -> float:
        return self._update_scale if self._correction_active() else 1.0

    def _observe_density_step(self, epoch_density: Optional[float]) -> Optional[float]:
        """Record this epoch's mean active fraction (rank 0 value)."""
        if epoch_density is not None:
            epoch_density = self._broadcast([epoch_density])[0]
            if math.isfinite(epoch_density) and epoch_density > 0.0:
                self.controller.observe_density(int(self.current_epoch), epoch_density)
        return epoch_density

    def _damped_scale_update(self, target: float, achieved: float) -> None:
        """Move the update scale a damped step toward reaching ``target``.

        Equivalent to alpha <- alpha^(1-beta) * (r * m*)^beta, with a bounded
        per-epoch change, a floor, and the cap alpha_max.
        """
        step = (target / achieved) ** SCALE_DAMPING
        self._update_scale *= min(max(step, SCALE_STEP_RANGE[0]), SCALE_STEP_RANGE[1])
        self._update_scale = min(max(self._update_scale, SCALE_FLOOR), self.max_scale)

    def _magnitude_step(
        self, achieved: float, scale_applied: float, epoch_density: Optional[float]
    ) -> Dict[str, Any]:
        """Set the next movement target and update scale."""
        epoch_density = self._observe_density_step(epoch_density)
        natural_path = achieved / max(float(scale_applied), 1e-12)
        delivery = None
        if self.controller.target is not None and self.controller.target > 0:
            delivery = achieved / self.controller.target
        record = self.controller.update_target(
            int(self.current_epoch),
            natural_path,
            self.controller.density_correction(),
            delivery,
        )
        self._damped_scale_update(record["target"], achieved)
        record["applied_scale"] = float(self._current_update_scale())
        metrics = {
            "s2jepa/m_star": record["m_star"],
            "s2jepa/ramp": record["ramp"],
            "s2jepa/target_path": record["target"],
            "s2jepa/next_update_scale": record["applied_scale"],
        }
        if delivery is not None:
            metrics["s2jepa/delivery"] = delivery
        if epoch_density is not None and math.isfinite(epoch_density):
            metrics["s2jepa/active_fraction"] = float(epoch_density)
        if self.controller.f_ref is not None:
            metrics["s2jepa/f_ref"] = float(self.controller.f_ref)
        if self.controller.density_ema is not None:
            metrics["s2jepa/density_ema"] = float(self.controller.density_ema)
        self.log_dict(metrics, sync_dist=False)
        self._save_history()
        return record

    # ------------------------------------------------------------------
    # Eligibility checks
    # ------------------------------------------------------------------
    def _saturation_check_step(self) -> None:
        """First check, at the end of warm-up (rank 0 decides)."""
        passed, mean = self.controller.decide_saturation()
        passed_f, mean = self._broadcast([1.0 if passed else 0.0, float("nan") if mean is None else mean])
        passed = passed_f > 0.5
        mean = mean if math.isfinite(mean) else None
        self.controller.apply_saturation(passed, mean)
        mean_txt = "none" if mean is None else f"{mean:.4f}"
        status = "active" if passed else "inactive for this run"
        print(
            f"[s2jepa] first eligibility check: saturated share {mean_txt} "
            f"(min {self.controller.min_saturated_share}) -> magnitude correction {status}"
        )
        self._save_history()

    def _movement_check_step(self, epoch: int) -> None:
        """Second check at the decision epoch; retried while data is missing."""
        mean_delivery, slope = self.controller.movement_stats()
        if mean_delivery is None or slope is None:
            code = 2.0
        else:
            code = 1.0 if self.controller.movement_verdict(mean_delivery, slope) == "stop" else 0.0
        mean_delivery, slope, code = self._broadcast(
            [
                float("nan") if mean_delivery is None else mean_delivery,
                float("nan") if slope is None else slope,
                code,
            ]
        )
        mean_delivery = mean_delivery if math.isfinite(mean_delivery) else None
        slope = slope if math.isfinite(slope) else None
        if code >= 1.5:
            self.controller.apply_movement_check(epoch, None, None, "hold")
            print(f"[s2jepa] second eligibility check deferred at epoch {epoch} (too few points)")
            self._save_history()
            return
        verdict = "stop" if code >= 0.5 else "keep"
        self.controller.apply_movement_check(epoch, mean_delivery, slope, verdict)
        self.log_dict(
            {
                "s2jepa/check_mean_delivery": float(mean_delivery),
                "s2jepa/check_movement_slope": float(slope),
                "s2jepa/check_stop": float(code),
            },
            sync_dist=False,
        )
        print(
            f"[s2jepa] second eligibility check at epoch {epoch}: "
            f"mean delivery {mean_delivery:.6f} (max {self.controller.max_delivery}), "
            f"movement slope {slope:.6f} (max {self.controller.max_movement_slope}) "
            f"-> {verdict}"
        )
        self._save_history()

    # ------------------------------------------------------------------
    # Curvature estimation
    # ------------------------------------------------------------------
    def _train_dataset(self):
        """The training dataset, reached without advancing the train loader."""
        trainer = getattr(self, "_trainer", None) or self.trainer
        candidates = [getattr(trainer, "train_dataloader", None)]
        combined = getattr(getattr(trainer, "fit_loop", None), "_combined_loader", None)
        flat = getattr(combined, "flattened", None)
        if flat:
            candidates.extend(flat)
        for loader in candidates:
            if loader is not None and not callable(loader):
                dataset = getattr(loader, "dataset", None)
                if dataset is not None:
                    return dataset
        raise RuntimeError("curvature estimation could not reach the training dataset")

    def _capture_curvature_batch(self) -> None:
        """Fix one seeded batch of training views for the whole run."""
        ds = self._train_dataset()
        n = min(self.curvature_batch_size, len(ds))
        seed = CURVATURE_SEED + 1000003 * self.curvature_batch_seed
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed % (2**32))
                idxs = torch.randperm(len(ds))[:n].tolist()
                v1, v2 = [], []
                for i in idxs:
                    sample = ds[i]
                    # pretraining datasets return (index, crops, target)
                    crops = sample[1] if len(sample) >= 3 else sample[0]
                    assert isinstance(crops, (list, tuple)) and len(crops) >= 2, (
                        "curvature estimation expects at least two views per sample"
                    )
                    v1.append(crops[0])
                    v2.append(crops[1])
                self._curvature_batch = (
                    torch.stack(v1).detach().float().cpu().clone(),
                    torch.stack(v2).detach().float().cpu().clone(),
                )
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        print(f"[s2jepa] fixed curvature batch of {n} samples (seed {seed})")

    def _curvature_loss(self, X1, X2, backbone, projector) -> torch.Tensor:
        """Training loss on the fixed batch with fixed projection vectors."""
        from solo.methods.rectified_lpjepa import Projections

        z1 = projector(backbone(X1))
        z2 = projector(backbone(X2))
        if self._curvature_pv is None:
            devices = [self.device] if self.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(CURVATURE_SEED)
                pv = Projections.get_projection_vectors(
                    z1.detach(),
                    z2.detach(),
                    self.num_projections,
                    self.projection_vectors_type,
                    self.proj_output_dim,
                )
            if isinstance(pv, (list, tuple)):
                pv = [t.detach().cpu() for t in pv]
            else:
                pv = pv.detach().cpu()
            self._curvature_pv = pv
        pv = self._curvature_pv
        if isinstance(pv, (list, tuple)):
            pv = [t.to(device=z1.device, dtype=z1.dtype) for t in pv]
        else:
            pv = pv.to(device=z1.device, dtype=z1.dtype)
        loss, _, _ = rectified_lp_jepa_loss(
            z1,
            z2,
            pv,
            target_distribution=self.target_distribution,
            invariance_loss_weight=self.invariance_loss_weight,
            rdm_reg_loss_weight=self.rdm_reg_loss_weight,
            mean_shift_value=self.mean_shift_value,
            lp_norm_parameter=self.lp_norm_parameter,
            chosen_sigma=self.chosen_sigma,
        )
        return loss

    def _power_iteration(self, backbone, projector) -> Optional[float]:
        """Largest Hessian eigenvalue by Hessian-vector power iteration.

        All random draws happen inside ``fork_rng``, so training randomness
        is unaffected by the measurement.
        """
        X1 = self._curvature_batch[0].to(self.device, non_blocking=True)
        X2 = self._curvature_batch[1].to(self.device, non_blocking=True)
        if not self.no_channel_last:
            X1 = X1.to(memory_format=torch.channels_last)
            X2 = X2.to(memory_format=torch.channels_last)
        params = [
            p for m in (backbone, projector) for p in m.parameters() if p.requires_grad
        ]
        devices = [self.device] if self.device.type == "cuda" else []
        lam = None
        with torch.enable_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(CURVATURE_SEED)  # fixes the target draw in the loss
            loss = self._curvature_loss(X1, X2, backbone, projector)
            grads = torch.autograd.grad(loss, params, create_graph=True)
            v = [torch.randn_like(p) for p in params]
            vnorm = math.sqrt(sum(float(x.pow(2).sum()) for x in v))
            v = [x / vnorm for x in v]
            for _ in range(self.curvature_power_iters):
                Hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)
                lam = sum(float((h * x).sum()) for h, x in zip(Hv, v))  # Rayleigh quotient
                hnorm = math.sqrt(sum(float(h.pow(2).sum()) for h in Hv))
                if not math.isfinite(hnorm) or hnorm == 0.0:
                    break
                v = [h.detach() / hnorm for h in Hv]
            del grads, v, loss
        return lam

    def _estimate_lambda_max(self) -> Optional[float]:
        """Estimate lambda_max on a detached copy of the encoder and projector."""
        if self._curvature_batch is None:
            return None
        try:
            if self._curvature_scratch is None:
                scratch = (copy.deepcopy(self.backbone), copy.deepcopy(self.projector))
                for m in scratch:
                    for p in m.parameters():
                        p.grad = None
                self._curvature_scratch = scratch
            with torch.no_grad():
                for live, copy_ in zip((self.backbone, self.projector), self._curvature_scratch):
                    for src, dst in zip(live.parameters(), copy_.parameters(), strict=True):
                        dst.copy_(src)
                    for src, dst in zip(live.buffers(), copy_.buffers(), strict=True):
                        dst.copy_(src)
            for m in self._curvature_scratch:
                m.train()
            return self._power_iteration(*self._curvature_scratch)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print("[s2jepa] curvature estimate skipped this epoch (out of memory)")
                return None
            raise

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def _broadcast(self, values: List[float]) -> List[float]:
        """Share rank 0's values so every rank applies the same decision."""
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            stats = torch.tensor(values, device=self.device, dtype=torch.float64)
            torch.distributed.broadcast(stats, src=0)
            return [v.item() for v in stats]
        return list(values)

    def _save_history(self) -> None:
        """Write the controller trace to ``s2jepa_history.json`` (rank 0 only)."""
        if self.trainer.global_rank != 0:
            return
        c = self.controller
        payload = {
            "pacing": c.records,
            "magnitude": c.magnitude_records,
            "eligibility": {
                "first_check_passed": c.saturation_passed,
                "saturated_mean": c.saturated_mean,
                "second_check": c.movement_check,
                "second_check_deferred_epochs": list(c.movement_check_holds),
            },
            "f_ref": c.f_ref,
        }
        log_dir = getattr(self.trainer, "log_dir", None) or "."
        try:
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "s2jepa_history.json"), "w") as f:
                json.dump(payload, f, indent=2)
        except OSError as e:
            print(f"[s2jepa] failed to save history: {e}")

    # mu, sigma and the controller state are plain attributes, so they are
    # stored explicitly for resuming. The fixed curvature batch and projection
    # vectors are stored so a resumed run measures the same function.
    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        super().on_save_checkpoint(checkpoint)
        checkpoint["s2jepa_state"] = {
            "mean_shift_value": self.mean_shift_value,
            "chosen_sigma": self.chosen_sigma,
            "controller": self.controller.state_dict(),
            "update_scale": self._update_scale,
            "curvature_batch": self._curvature_batch,
            "curvature_pv": self._curvature_pv,
        }

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        super().on_load_checkpoint(checkpoint)
        state = checkpoint.get("s2jepa_state")
        if state is None:
            return
        self.mean_shift_value = state["mean_shift_value"]
        self.chosen_sigma = state["chosen_sigma"]
        self.controller.load_state_dict(state["controller"])
        self._update_scale = state["update_scale"]
        self._curvature_batch = state["curvature_batch"]
        self._curvature_pv = state["curvature_pv"]
        print(
            f"[s2jepa] restored controller state: mu={self.mean_shift_value:.4f}, "
            f"update scale={self._update_scale:.4f}"
        )
