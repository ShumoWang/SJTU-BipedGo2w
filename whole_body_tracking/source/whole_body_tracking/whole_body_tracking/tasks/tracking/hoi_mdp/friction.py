"""Reset-only box friction curriculum for HOI training."""

import torch
from isaaclab.managers import ManagerTermBase


class BoxFrictionCurriculum(ManagerTermBase):
    """Hold high friction, ramp linearly, and then hold the target friction."""

    event_name = "box_friction_curriculum"
    high_friction = (2.0, 2.0)
    low_friction = (0.6, 0.4)
    # High friction only until the policy works without the virtual object force (it decays over the first
    # 10k iterations); evaluations showed no gain at friction 2.0 after about 11k-13k iterations.
    high_iterations = 12_000
    ramp_iterations = 5_000
    low_iterations = 30_000

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_name"]]
        self.high_iterations = cfg.params.get("high_iterations", self.high_iterations)
        self.ramp_iterations = cfg.params.get("ramp_iterations", self.ramp_iterations)
        self.set_iteration(0)
        # Track the target last assigned to each clone to skip redundant PhysX writes.
        self._last_applied = torch.full((env.num_envs,), -1.0, device="cpu")

    def set_iteration(self, iteration: int) -> None:
        """Publish the next reset's target without changing active episodes."""
        self.progress = min(max((iteration + 1 - self.high_iterations) / self.ramp_iterations, 0.0), 1.0)
        if self.progress == 1.0:
            self.target = self.low_friction
        else:
            self.target = tuple(
                high + self.progress * (low - high)
                for high, low in zip(self.high_friction, self.low_friction)
            )

    def __call__(
        self, env, env_ids, asset_name: str, high_iterations: int | None = None, ramp_iterations: int | None = None
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device="cpu")
        else:
            env_ids = env_ids.cpu()
        env_ids = env_ids[self._last_applied[env_ids] != self.progress]
        if env_ids.numel() == 0:
            return

        view = self.asset.root_physx_view
        materials = view.get_material_properties()
        materials[env_ids, :, 0] = self.target[0]
        materials[env_ids, :, 1] = self.target[1]
        view.set_material_properties(materials, env_ids)
        self._last_applied[env_ids] = self.progress

    def log_metrics(self, writer, iteration: int) -> None:
        """Read back the mean across all box shapes and environments."""
        materials = self.asset.root_physx_view.get_material_properties()
        actual = materials[..., :2].mean(dim=(0, 1))
        for axis, name in enumerate(("static", "dynamic")):
            writer.add_scalar(f"Curriculum/box_{name}_friction_target", self.target[axis], iteration)
            writer.add_scalar(f"Curriculum/box_{name}_friction_applied_mean", actual[axis].item(), iteration)
        writer.add_scalar("Curriculum/box_friction_ramp_progress", self.progress, iteration)
