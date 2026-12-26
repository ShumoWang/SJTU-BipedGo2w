"""State representation and training windows of the motion planner.

One frame is 34 numbers (STATE_LAYOUT). A window taken at frame k consists of
  history: measured states k-2, k-1, k            (what the planner sees when it is called)
  goal:    final box pose of the clip             (where the box has to go)
  target:  reference frames k ... k+63            (what the planner has to generate; frame k is the
           reference the tracker consumes together with measured state k)
Horizontal positions and headings are relative to the measured robot at frame k; heights stay absolute.
"""

import math

import torch

LEG_JOINTS, WHEEL_JOINTS = 12, 4
STATE_LAYOUT = {"base_pos": 3, "base_rot6d": 6, "leg_pos": 12, "wheel_vel": 4, "box_pos": 3, "box_rot6d": 6}
STATE_DIM = sum(STATE_LAYOUT.values())
GOAL_DIM = 9  # box position (3) and 6D rotation (6)
# World-frame storage of one frame: base pos/quat, leg positions, wheel velocities, box pos/quat (quaternions wxyz).
WORLD_LAYOUT = {"base_pos": 3, "base_quat": 4, "leg_pos": 12, "wheel_vel": 4, "box_pos": 3, "box_quat": 4}
WORLD_DIM = sum(WORLD_LAYOUT.values())


def split(x, layout):
    return dict(zip(layout, torch.split(x, list(layout.values()), dim=-1), strict=True))


def quat_to_matrix(q):
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).unflatten(-1, (3, 3))


def matrix_to_quat(m):
    """Rotation matrix to wxyz quaternion, using the best conditioned of the four candidate formulas."""
    a, b, c = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    scale = torch.stack([1 + a + b + c, 1 + a - b - c, 1 - a + b - c, 1 - a - b + c], dim=-1)
    zy, xz, yx = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    xy, zx, yz = m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2]
    rows = torch.stack([
        torch.stack([scale[..., 0], zy, xz, yx], -1), torch.stack([zy, scale[..., 1], xy, zx], -1),
        torch.stack([xz, xy, scale[..., 2], yz], -1), torch.stack([yx, zx, yz, scale[..., 3]], -1),
    ], dim=-2)
    best = scale.argmax(-1)[..., None, None].expand(*scale.shape[:-1], 1, 4)
    return torch.nn.functional.normalize(rows.gather(-2, best).squeeze(-2), dim=-1)


def matrix_to_rot6d(m):
    return torch.cat([m[..., 0], m[..., 1]], dim=-1)  # first two columns


def rot6d_to_matrix(d):
    x = torch.nn.functional.normalize(d[..., :3], dim=-1)
    y = torch.nn.functional.normalize(d[..., 3:] - (x * d[..., 3:]).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.linalg.cross(x, y)], dim=-1)


def planning_frame(base_pos, base_quat):
    """Horizontal origin and heading rotation of the robot.

    The heading comes from the wheel axis (body y): on two wheels the body x axis points almost straight up,
    so the usual yaw angle is ill defined.
    """
    axis = quat_to_matrix(base_quat)[..., 1]
    yaw = torch.atan2(axis[..., 1], axis[..., 0]) - math.pi / 2
    c, s, o, i = yaw.cos(), yaw.sin(), torch.zeros_like(yaw), torch.ones_like(yaw)
    rotation = torch.stack([c, -s, o, s, c, o, o, o, i], dim=-1).unflatten(-1, (3, 3))
    origin = torch.cat([base_pos[..., :2], o[..., None]], dim=-1)
    return origin, rotation


def front_towards_robot(box_quat, box_pos, base_pos):
    """The box looks the same after a half turn about its vertical axis: call the side nearer the robot its front.

    Decide once per carry, and turn the goal by the same half turn. All recorded motions follow this convention.
    """
    seen = (box_pos - base_pos)[..., :2]
    x_axis = quat_to_matrix(box_quat)[..., :2, 0]
    w, x, y, z = box_quat.unbind(-1)
    return torch.where(((x_axis * seen).sum(-1) < 0)[..., None], torch.stack([-z, y, -x, w], dim=-1), box_quat)


def to_local(world, origin, rotation):
    """World-frame states (batch, frames, WORLD_DIM) to planner states (batch, frames, STATE_DIM)."""
    w = split(world, WORLD_LAYOUT)
    inverse, origin = rotation.transpose(-1, -2)[:, None], origin[:, None]
    return torch.cat([
        (inverse @ (w["base_pos"] - origin)[..., None])[..., 0], matrix_to_rot6d(inverse @ quat_to_matrix(w["base_quat"])),
        w["leg_pos"], w["wheel_vel"],
        (inverse @ (w["box_pos"] - origin)[..., None])[..., 0], matrix_to_rot6d(inverse @ quat_to_matrix(w["box_quat"])),
    ], dim=-1)


def to_world(local, origin, rotation):
    """Inverse of to_local; accepts imperfect network output (rotations are orthonormalized)."""
    s = split(local, STATE_LAYOUT)
    rotation, origin = rotation[:, None], origin[:, None]
    return torch.cat([
        (rotation @ s["base_pos"][..., None])[..., 0] + origin, matrix_to_quat(rotation @ rot6d_to_matrix(s["base_rot6d"])),
        s["leg_pos"], s["wheel_vel"],
        (rotation @ s["box_pos"][..., None])[..., 0] + origin, matrix_to_quat(rotation @ rot6d_to_matrix(s["box_rot6d"])),
    ], dim=-1)


def waiting_frames(reference, clip_length, within=15):
    """Frames before the box is lifted at which the reference stands still for the next `within` frames.

    The planner sees only a few frames, so it cannot tell how long the robot has been waiting. Trained on such
    windows it answers "keep waiting" forever once the robot stands in front of the box.
    """
    waiting = torch.zeros(len(reference), dtype=torch.bool, device=reference.device)
    begin = 0
    for length in clip_length.tolist():
        clip = split(reference[begin:begin + length], WORLD_LAYOUT)
        still = torch.ones(length, dtype=torch.bool, device=reference.device)
        now = torch.arange(length, device=reference.device)
        for ahead in range(1, within + 1):
            later = (now + ahead).clamp_max(length - 1)
            cosine = (clip["base_quat"] * clip["base_quat"][later]).sum(-1).abs().clamp_max(1.0)
            still &= (clip["base_pos"][later] - clip["base_pos"]).norm(dim=-1) < 0.01
            still &= 2 * torch.acos(cosine) < math.radians(1.5)
            still &= (clip["leg_pos"][later] - clip["leg_pos"]).abs().amax(-1) < 0.03
        lifted = (clip["box_pos"][:, 2] > clip["box_pos"][0, 2] + 0.02).long().cumsum(0) > 0
        waiting[begin:begin + length] = still & ~lifted
        begin += length
    return waiting


class PlannerWindows:
    """(rollout, frame) windows of one split, cut and converted in batches on the chosen device.

    With skip_waiting no window starts at a frame at which the robot only waits (see waiting_frames).
    """

    def __init__(self, path, split="train", device="cpu", history=3, horizon=64, skip_waiting=False):
        data = torch.load(path, map_location=device, weights_only=True)
        self.device, self.history, self.horizon = device, history, horizon
        self.measured, self.reference = data["measured"], data["reference"]
        self.clip_names, self.joint_names, self.fps = data["clip_names"], data["joint_names"], data["fps"]
        self.rollout_clip, self.rollout_offset = data["rollout_clip"], data["rollout_offset"]
        self.clip_offset, self.clip_length = data["clip_offset"], data["clip_length"]
        self.stats = data["stats"]
        keep = data["clip_is_val"][self.rollout_clip]
        rollouts = (keep if split == "val" else ~keep).nonzero().flatten()
        lengths = self.clip_length[self.rollout_clip[rollouts]]
        self.window_rollout = torch.repeat_interleave(rollouts, lengths)
        starts = torch.repeat_interleave(lengths.cumsum(0) - lengths, lengths)
        self.window_frame = torch.arange(len(starts), device=device) - starts
        if skip_waiting:
            waiting = waiting_frames(self.reference, self.clip_length)
            use = ~waiting[self.clip_offset[self.rollout_clip[self.window_rollout]] + self.window_frame]
            self.window_rollout, self.window_frame = self.window_rollout[use], self.window_frame[use]

    def __len__(self):
        return len(self.window_frame)

    def raw(self, index):
        """Unnormalized windows plus the frame needed to convert the target back to the world."""
        rollout, frame = self.window_rollout[index], self.window_frame[index]
        clip = self.rollout_clip[rollout]
        last = self.clip_length[clip] - 1
        past = torch.arange(1 - self.history, 1, device=self.device)
        future = torch.arange(self.horizon, device=self.device)
        # Before the first frame the state is repeated; after the last one the robot stands still.
        history = self.measured[self.rollout_offset[rollout][:, None] + (frame[:, None] + past).clamp_min(0)]
        target_frames = torch.minimum(frame[:, None] + future, last[:, None])
        target = self.reference[self.clip_offset[clip][:, None] + target_frames]
        final = self.reference[self.clip_offset[clip] + last][:, None]
        now = split(history[:, -1], WORLD_LAYOUT)
        origin, rotation = planning_frame(now["base_pos"], now["base_quat"])
        return {
            "history": to_local(history, origin, rotation), "goal": to_local(final, origin, rotation)[:, 0, -GOAL_DIM:],
            "target": to_local(target, origin, rotation), "origin": origin, "rotation": rotation, "target_world": target,
        }

    def normalize(self, x, kind):
        return (x - self.stats[f"{kind}_mean"]) / self.stats[f"{kind}_std"]

    def denormalize(self, x, kind):
        return x * self.stats[f"{kind}_std"] + self.stats[f"{kind}_mean"]

    def batch(self, index):
        """Network inputs and answers: history (B, 3, 34), goal (B, 9), target (B, 64, 34)."""
        raw = self.raw(index)
        return tuple(self.normalize(raw[kind], kind) for kind in ("history", "goal", "target"))

    def sample(self, batch_size):
        return self.batch(torch.randint(len(self), (batch_size,), device=self.device))
