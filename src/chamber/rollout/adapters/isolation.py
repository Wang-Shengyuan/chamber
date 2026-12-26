"""Scene-specific reset helpers for native adapters."""


class SceneResetMixin:
    def isaac_lane_reset(self, reset, seed_for_lane, env_roots, scene_cfg):
        """Configure an Isaac Lab InteractiveSceneCfg before launch, then wrap reset.

        Only the grid cloner receives the larger spacing. Keep the adapter's
        local mesh sizes, material UVs and layout bounds in their original units.
        """
        import omni.usd

        if len(env_roots) > 1 and self.spacing_m is not None:
            scene_cfg.env_spacing = max(scene_cfg.env_spacing, self.spacing_m)
        return self.wrap_reset(reset, seed_for_lane, omni.usd.get_context().get_stage, env_roots)
