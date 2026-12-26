"""Optional trainer dependencies for the SkyRL adapter."""


def load_hooks(cls):
    from skycap import CapturePool, PathRuleError
    from skycap.paths import load_rule
    from skyrl.integration.harbor.trial_metrics import TrialAttempts, trial_metrics
    from skyrl.integration.harbor_skycap.compose import TrialOutcome, compose, split
    from skyrl.train.generators.utils import build_vllm_cache_salt
    from skyrl.train.utils.rate_limiter import create_rate_limiter

    return cls(
        CapturePool=CapturePool,
        PathRuleError=PathRuleError,
        load_rule=load_rule,
        compose=compose,
        split=split,
        TrialOutcome=TrialOutcome,
        TrialAttempts=TrialAttempts,
        trial_metrics=trial_metrics,
        build_vllm_cache_salt=build_vllm_cache_salt,
        create_rate_limiter=create_rate_limiter,
    )
