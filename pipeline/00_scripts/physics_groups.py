"""Physics-group taxonomy of the engineered feature columns."""
import re as _re

# Physics-group taxonomy: features classified by the engineer_features()
# section that produced them (exact name / prefix / suffix), matching the
# seven physics families of Appendix A plus Statistical/Temporal/Metadata.

PHYSICS_FAMILY_EXACT = {
    'effective_decay_tau': 'Effective Decay', 'decay_rate': 'Effective Decay',
    'decay_fit_r2': 'Effective Decay', 'decay_non_exponentiality': 'Effective Decay',
    'valid_decay_window': 'Effective Decay',
    'rf_mismatch_rms_pre': 'RF Mismatch', 'rf_mismatch_rms_post': 'RF Mismatch',
    'rf_mismatch_max_excursion': 'RF Mismatch', 'rf_mismatch_settling_time': 'RF Mismatch',
    'control_settling_time': 'RF Mismatch',  # alias of rf_mismatch_settling_time (see prepare_data_cluster_v6.py:969)
    'reflected_saturation_fraction': 'RF Mismatch',
    'control_saturation_fraction': 'RF Mismatch',  # alias of reflected_saturation_fraction (prepare_data_cluster_v6.py) -- newly survives correlation-dedup post-V6-fix since two constant-valued columns correlate as NaN, not 1.0
    'phase_std_pre': 'RF Mismatch', 'phase_std_post': 'RF Mismatch',  # co-located cavity-phase jitter, computed in the RF-mismatch block
    'phase_jitter_rms': 'Phase Stability', 'phase_noise_slope': 'Phase Stability',
    'phase_excursion_pp': 'Phase Stability', 'phase_psd_integral': 'Phase Stability',
    'forward_power_mean': 'RF Power Flow', 'reflected_power_mean': 'RF Power Flow',
    'power_imbalance_rms': 'RF Power Flow', 'power_jump_at_trigger': 'RF Power Flow',
    'power_reflection_ratio': 'RF Power Flow',
    # 'beam_present' (V6 and earlier) / 'feed_forward_enabled' (V7+, 2026-09-09 rename --
    # same underlying header field, was mislabeled as beam presence, see
    # prepare_data_cluster_v7.py's module docstring): kept both keys so this taxonomy
    # works unchanged against either dataset version.
    'beam_present': 'Metadata/Status', 'feed_forward_enabled': 'Metadata/Status',
    'llrf_loop_closed': 'Metadata/Status', 'rf_drive_on': 'Metadata/Status',
}
PHYSICS_FAMILY_PREFIX = {
    'detuning_': 'Cavity-Phase Rate', 'microphonics_': 'Microphonics',
    'mod_amplitude_': 'Modulator Command', 'mod_phase_': 'Modulator Command',
    'meta_': 'Metadata/Status',
}
STATISTICAL_SUFFIXES = ('_mean', '_std', '_skewness', '_kurtosis', '_min', '_max', '_range',
                         '_median', '_q1', '_q3', '_iqr', '_rms', '_crest_factor',
                         '_peak_count', '_energy', '_zero_crossings', '_autocorr_lag1')
TEMPORAL_SUFFIXES = ('_trend_slope', '_trend_acceleration', '_cusum_max', '_cusum_min',
                      '_early_late_diff', '_early_late_ratio', '_var_ratio_late_early',
                      '_velocity_mean', '_velocity_std', '_velocity_max',
                      '_accel_mean', '_accel_std', '_accel_max')
_SEGMENT_PATTERN = _re.compile(r'_segment_(early|mid_early|mid|mid_late|late)_(mean|std|slope)$')


def get_physics_group(feature_name):
    """Classify a feature by the section of engineer_features() that produced
    it (exact name / prefix / suffix, verified 100% coverage against the real
    V6 feature set), not by a substring heuristic."""
    if feature_name in PHYSICS_FAMILY_EXACT:
        return PHYSICS_FAMILY_EXACT[feature_name]
    for prefix, group in PHYSICS_FAMILY_PREFIX.items():
        if feature_name.startswith(prefix):
            return group
    if _SEGMENT_PATTERN.search(feature_name):
        return 'Temporal'
    for suf in TEMPORAL_SUFFIXES:
        if feature_name.endswith(suf):
            return 'Temporal'
    for suf in STATISTICAL_SUFFIXES:
        if feature_name.endswith(suf):
            return 'Statistical'
    return 'Other'


# detuning_* features are the time derivative of the regulated cavity
# phase, not the detuning (that needs Q_L per cavity, Appendix A).
PHYSICS_FAMILIES = ['Effective Decay', 'Cavity-Phase Rate', 'Microphonics',
                    'RF Mismatch', 'Modulator Command', 'Phase Stability',
                    'RF Power Flow']
GROUP_NAMES = PHYSICS_FAMILIES + ['Statistical', 'Temporal',
                                  'Metadata/Status', 'Other']
