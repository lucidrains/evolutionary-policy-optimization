#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "fire", "mujoco>=3.12,<4.0", "mlx", "numpy", "torch", "tqdm", "einops",
#     "imageio", "imageio-ffmpeg", "matplotlib", "pillow",
#     "evolutionary-policy-optimization",
#     "mujoco_warp_lucidrains_fork[mlx]>=0.0.9",
#     "x-mlps-pytorch>=0.7.2",
#     "env-ssl-wrapper>=0.5.13",
#     "x-ppo>=0.1.0",
#     "setuptools",
# ]
# [tool.uv.sources]
# evolutionary-policy-optimization = { path = ".", editable = true }
# ///

# microduck 16x16 rgb vision obstacle avoidance (EPO + SGS + V-Simba)
# V-Simba, Kim et al. - https://arxiv.org/abs/2608.07870
# Impoola, Trumpp et al. - https://arxiv.org/abs/2503.05546

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import fire
import imageio
import mlx.core as mx
import mujoco
import numpy as np
import torch
from einops import rearrange
from env_ssl_wrapper import SuccessGuidedSamplingWrapper
from mujoco_warp.mps.robot import BatchedEngine
from PIL import Image, ImageDraw
from torch import nn, cat
from torch.nn import Linear, Module, RMSNorm, Sequential
from tqdm import tqdm
from x_mlps_pytorch import VisionSimba

from cpg import CPG
from evolutionary_policy_optimization import (
    EPO,
    Actor,
    Agent,
    Critic,
    LatentGenePool,
    rescale_from_to,
)

# deps

def ensure_microduck_assets():
    path = Path(__file__).resolve().parent.parent / 'microduck_rl'
    if path.exists():
        return

    url = 'https://github.com/pollen-robotics/microduck_rl'
    print(f'[deps] cloning {url} -> {path}')
    subprocess.run(['git', 'clone', '--depth', '1', url, str(path)], check = True)

ensure_microduck_assets()

# constants

MJCF = Path(__file__).resolve().parent.parent / 'microduck_rl' / 'src' / 'mjlab_microduck' / 'robot' / 'microduck' / 'scene_walk.xml'

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1.0 / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS

KP_MULT = 3.0
KV = 0.1
ACTION_SCALE = np.array([
    0.48, 0.35, 0.50, 0.50, 0.48,   # left leg
    0.15, 0.15, 0.18, 0.12,         # head / neck
    0.48, 0.35, 0.50, 0.50, 0.48,   # right leg
], dtype = np.float64)
POLICY_RANGE = (-1.0, 1.0)
ACTION_INTERFACE_RANGE = (-1.5, 1.5)

# 16x16 rgb head camera(s) (single eye or two-eye stereoscopic)

VISION_H = 16
VISION_W = 16
VISION_C = 3
STEREO_CAMERAS = ('head_camera_left', 'head_camera_right')
STEREO_BASELINE = 0.06
VISION_SHAPE = (VISION_C, VISION_H, VISION_W)
STEREO_VISION_SHAPE = (len(STEREO_CAMERAS), VISION_C, VISION_H, VISION_W)
HEAD_CAM_FOVY = 75.0
HEAD_CAM_PITCH_DOWN_DEG = 12.0

def is_stereo_shape(vision_shape):
    return vision_shape is not None and len(vision_shape) == 4 and int(vision_shape[0]) > 1

# cpg gait & steering

CPG_FREQ = 2.0
FORCED_SWING = 0.25
CPG_KNEE_SCALE = 1.6
CPG_ANKLE_SCALE = 0.55
CPG_ROLL_AMP = 0.035
CPG_RAMP_CYCLES = 1.0
STEER_HIP_PITCH_GAIN = 0.16
STEER_HIP_YAW_GAIN = 0.30
STEER_HIP_ROLL_GAIN = 0.035

# corridor & full-width obstacle columns (|y| up to 0.27 seals outer lanes)

NUM_OBSTACLES = 4
OBS_HALF_X = 0.060
OBS_HALF_Y = 0.080
OBS_HALF_Z = 0.160
CORRIDOR_HALF_W = 0.42
CORRIDOR_MARGIN = 0.065
DUCK_RADIUS = 0.065
OBS_COLLIDE_CLEAR = DUCK_RADIUS + 0.003
OBS_PROX_MARGIN = 0.22
PARKED_OBS_POS = np.array([-6.0, 0.0, -2.0], dtype = np.float32)

OBS_COLORS = (
    (0.96, 0.16, 0.10, 1.0),
    (0.98, 0.42, 0.08, 1.0),
    (0.94, 0.12, 0.34, 1.0),
    (0.96, 0.62, 0.06, 1.0),
)
CORRIDOR_COLOR = (0.10, 0.72, 0.90, 1.0)
FLOOR_RGB1 = (0.24, 0.34, 0.44)
FLOOR_RGB2 = (0.14, 0.22, 0.32)

# rewards

TARGET_SPEED = 0.16
PROGRESS_WEIGHT = 10.0
SPEED_TRACK_WEIGHT = 1.5
SPEED_TRACK_STD = 0.025
UPRIGHT_WEIGHT = 2.0
UPRIGHT_STD = 0.05
POSE_WEIGHT = 1.0
HEAD_STAB_WEIGHT = 0.55
ACTION_RATE_WEIGHT = -0.10
STEER_RATE_WEIGHT = -0.04
BODY_ANG_VEL_WEIGHT = -0.03
ANGULAR_MOMENTUM_WEIGHT = -0.015
FOOT_SLIP_WEIGHT = -0.08
FOOT_CLEARANCE_WEIGHT = -0.40
FOOT_CLEARANCE_TARGET = 0.02
AIR_TIME_MIN = 0.10
AIR_TIME_MAX = 0.25
AIR_TIME_WEIGHT = 2.5
AIR_TIME_RAMP_EPISODES = 640
FOOT_HEIGHT_WEIGHT = 2.5
FOOT_HEIGHT_CLEAR = 0.01
FOOT_HEIGHT_CAP = 0.02
FLOOR_CLIP_PENALTY = -5.0
NAN_PENALTY = -10.0
OBS_COLLISION_PENALTY = -30.0
WALL_COLLISION_PENALTY = -25.0
OBS_PROX_WEIGHT = -6.0
WALL_PROX_WEIGHT = -3.5
OBS_CLEARED_BONUS = 25.0
HEADING_PENALTY_WEIGHT = -0.5

POSE_STDS = np.array([
    0.35, 0.08, 0.42, 0.42, 0.28,
    0.20, 0.20, 0.18, 0.18,
    0.35, 0.08, 0.42, 0.42, 0.28,
])
LEG_MASK = np.array([True] * 5 + [False] * 4 + [True] * 5)
HEAD_MASK = ~LEG_MASK

TRUNK_BODY = 1
FREE_QPOS_DIM = 7
FREE_QVEL_DIM = 6
QUAT_OFFSET = 3
NUM_FEET = 2
FEET = ('left', 'right')
WORLD_UP = np.array([0.0, 0.0, 1.0])
MIN_TRUNK_Z = 0.065
MIN_UPRIGHTNESS = 0.52
RESET_Z_RANGE = (0.0, 0.008)
RESET_JOINT_NOISE = 0.035
RESET_VEL_NOISE = 0.06

# video layout

CHASE_SIZE = (480, 640)
PANEL_W = 288
EYE_TILE = 224
PIP_SIZE = 112

# math & mjcf helpers

def quat_to_mat(q):
    q = np.asarray(q, np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)

def quat_mul(u, v):
    w1, x1, y1, z1 = np.moveaxis(np.asarray(u, np.float64), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(v, np.float64), -1, 0)
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)

def quat_yaw(q):
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))

def matmul33(m, v):
    return np.einsum('...ij,...j->...i', m, v)

def head_camera_quat(pitch_down_deg = HEAD_CAM_PITCH_DOWN_DEG):
    # orient jaw_soft camera along robot +X, pitched down slightly
    q0 = np.array([math.cos(-math.pi / 4.0), 0.0, 0.0, math.sin(-math.pi / 4.0)])
    p = math.radians(-pitch_down_deg)
    qp = np.array([math.cos(0.5 * p), math.sin(0.5 * p), 0.0, 0.0])
    return quat_mul(q0, qp)

def compile_vision_avoid_model(mjcf_path = MJCF, kp_mult = KP_MULT, kv = KV, stereo_baseline = STEREO_BASELINE):
    spec = mujoco.MjSpec.from_file(str(mjcf_path))

    # forward head camera + left/right stereoscopic eye pair on jaw_soft (+Y left, -Y right)

    q_cam = head_camera_quat()
    head_cam_pos = None
    for cam in spec.cameras:
        if cam.name == 'head_camera':
            cam.quat[:] = q_cam
            cam.fovy = HEAD_CAM_FOVY
            head_cam_pos = cam.pos.copy()

    if head_cam_pos is not None:
        assert stereo_baseline >= 0.0
        half_base = 0.5 * float(stereo_baseline)
        jaw = spec.body('jaw_soft')
        for cname, dy in zip(STEREO_CAMERAS, (+half_base, -half_base)):
            c = jaw.add_camera()
            c.name = cname
            c.pos[:] = [head_cam_pos[0], head_cam_pos[1] + dy, head_cam_pos[2]]
            c.quat[:] = q_cam
            c.fovy = HEAD_CAM_FOVY

    # invisible obstacle-contact capsules (contype=4, conaffinity=8)

    for bname, gname, pos, size in (
        ('trunk_base', 'torso_obs_col', [0.0, 0.0, 0.01], [0.048, 0.025, 0.0]),
        ('jaw_soft', 'head_obs_col', [0.0, 0.0, -0.02], [0.045, 0.025, 0.0]),
        ('ankle_left', 'lfoot_obs_col', [0.0, -0.01, -0.01], [0.032, 0.018, 0.0]),
        ('ankle_right', 'rfoot_obs_col', [0.0, -0.01, -0.01], [0.032, 0.018, 0.0]),
    ):
        g = spec.body(bname).add_geom()
        g.name, g.type = gname, mujoco.mjtGeom.mjGEOM_CAPSULE
        g.pos[:], g.size[:] = pos, size
        g.contype, g.conaffinity, g.group, g.density = 4, 8, 3, 0.0
        g.rgba[:] = [0.0, 0.0, 0.0, 0.0]

    # repositionable obstacle pillars

    for i in range(NUM_OBSTACLES):
        g = spec.worldbody.add_geom()
        g.name, g.type = f'obs_{i}', mujoco.mjtGeom.mjGEOM_BOX
        g.pos[:] = [0.5 + 0.45 * i, 0.0, OBS_HALF_Z]
        g.size[:] = [OBS_HALF_X, OBS_HALF_Y, OBS_HALF_Z]
        g.contype, g.conaffinity, g.group = 8, 4, 0
        g.rgba[:] = OBS_COLORS[i % len(OBS_COLORS)]

    # corridor side curbs

    for side, sy in (('left', CORRIDOR_HALF_W), ('right', -CORRIDOR_HALF_W)):
        g = spec.worldbody.add_geom()
        g.name, g.type = f'corridor_{side}', mujoco.mjtGeom.mjGEOM_BOX
        g.pos[:], g.size[:] = [1.4, sy, 0.055], [2.6, 0.020, 0.055]
        g.contype, g.conaffinity, g.group = 8, 4, 0
        g.rgba[:] = CORRIDOR_COLOR

    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= kp_mult
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -kv
    return model

# mlx physics + metal 16x16 vision engine

class MicroduckVisionEngine(BatchedEngine):
    def __init__(self, model, nworld, coop = True, stereo = True):
        super().__init__(model, nworld = nworld, coop = coop, tree = False)
        self.model = model
        self.stereo = bool(stereo)
        self._geom_pos_table = np.broadcast_to(
            model.geom_pos[None].astype(np.float32), (nworld, model.ngeom, 3)
        ).copy()

        world_geoms = [
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == 0 and int(model.geom_group[g]) == 0
        ]
        obs_names = {f'obs_{i}' for i in range(NUM_OBSTACLES)}
        no_obs_geoms = [
            g for g in world_geoms
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '') not in obs_names
        ]

        cam_kw = dict(
            camera = STEREO_CAMERAS if self.stereo else 'head_camera',
            width = VISION_W,
            height = VISION_H,
            checker_scale = 4.0,
            checker_rgb1 = FLOOR_RGB1,
            checker_rgb2 = FLOOR_RGB2,
            haze_dist = 8.0,
        )
        self.renderer = self.make_renderer(model, geom_ids = world_geoms, **cam_kw)
        self.no_obs_renderer = self.make_renderer(model, geom_ids = no_obs_geoms, **cam_kw)

    def set_ctrl(self, ctrl):
        self.ctrl = mx.array(np.asarray(ctrl, np.float32))

    def sync_all(self, rgb = None):
        arrs = [
            self.qpos, self.qvel, self.xmat, self.xpos, self.cvel,
            self.xipos, self.cinert, self.geom_xpos, self.subtree_com,
            self.pair_conct,
        ]
        if rgb is not None:
            arrs.append(rgb)
        mx.eval(*arrs)

    def set_rows_batch(self, rows, qpos, qvel):
        q, v, w = np.array(self.qpos), np.array(self.qvel), np.array(self.warm)
        idx = np.asarray(rows, np.int64).reshape(-1)
        q[idx] = np.asarray(qpos, np.float32)
        v[idx] = np.asarray(qvel, np.float32)
        w[idx] = 0.0
        self.qpos, self.qvel, self.warm = mx.array(q), mx.array(v), mx.array(w)
        self._kin_dirty = True

    def set_obstacles(self, rows, obs_gids, positions):
        idx = np.asarray(rows, np.int64).reshape(-1)
        pos = np.asarray(positions, np.float32).reshape(len(idx), len(obs_gids), 3)
        self._geom_pos_table[idx[:, None], obs_gids[None, :]] = pos
        self.set_world_tables(idx, geom_pos = self._geom_pos_table[idx])

    def snapshot_rows(self, rows):
        mx.eval(self.qpos, self.qvel)
        return np.asarray(self.qpos)[rows].copy(), np.asarray(self.qvel)[rows].copy()

    def restore_rows(self, rows, qpos, qvel):
        q, v = np.array(self.qpos), np.array(self.qvel)
        q[rows], v[rows] = qpos, qvel
        self.qpos, self.qvel = mx.array(q), mx.array(v)
        self._kin_dirty = True

    def foot_contacts(self, geoms):
        pc = np.asarray(self.pair_conct)
        g1, g2 = self.rig.pair_g1, self.rig.pair_g2
        return np.stack([(pc[:, (g1 == g) | (g2 == g)] > 0).any(axis = 1) for g in geoms], axis = 1)

    def obstacle_contacts(self, obs_gids):
        pc = np.asarray(self.pair_conct)
        g1, g2 = self.rig.pair_g1, self.rig.pair_g2
        mask = np.isin(g1, obs_gids) | np.isin(g2, obs_gids)
        return (pc[:, mask] > 0).any(axis = 1) if mask.any() else np.zeros(self.nworld, bool)

# obstacle layouts & sgs curriculum

def sample_obstacle_layout(rng, mode):
    pos = np.tile(PARKED_OBS_POS[None], (NUM_OBSTACLES, 1)).astype(np.float32)
    active = np.zeros(NUM_OBSTACLES, bool)

    if mode == 'open':
        return pos, active

    if mode in ('single_left', 'single_center', 'single_right', 'single_rand'):
        x0 = float(rng.uniform(0.42, 0.56))
        y_ranges = dict(
            single_rand = (-0.27, 0.27),
            single_left = (0.08, 0.27),
            single_right = (-0.27, -0.08),
            single_center = (-0.06, 0.06),
        )
        pos[0] = [x0, float(rng.uniform(*y_ranges[mode])), OBS_HALF_Z]
        active[0] = True
        return pos, active

    if mode in ('double_lr', 'double_rl', 'double_rand'):
        x0 = float(rng.uniform(0.42, 0.54))
        x1 = x0 + float(rng.uniform(0.58, 0.72))
        if mode == 'double_lr':
            y0, y1 = float(rng.uniform(0.08, 0.27)), float(rng.uniform(-0.27, -0.10))
        elif mode == 'double_rl':
            y0, y1 = float(rng.uniform(-0.27, -0.08)), float(rng.uniform(0.10, 0.27))
        else:
            s0 = float(rng.choice([-1.0, 1.0]))
            y0, y1 = s0 * float(rng.uniform(0.00, 0.27)), -s0 * float(rng.uniform(0.12, 0.27))
        pos[0], pos[1] = [x0, y0, OBS_HALF_Z], [x1, y1, OBS_HALF_Z]
        active[:2] = True
        return pos, active

    # multi-obstacle alternating full-width slalom

    x0 = float(rng.uniform(0.44, 0.56))
    if mode == 'slalom_left':
        y0, side = float(rng.uniform(0.08, 0.27)), 1.0
    elif mode == 'slalom_right':
        y0, side = float(rng.uniform(-0.27, -0.08)), -1.0
    elif mode == 'slalom_center':
        y0, side = float(rng.uniform(-0.06, 0.06)), float(rng.choice([-1.0, 1.0]))
    else:
        y0 = float(rng.uniform(-0.27, 0.27))
        side = 1.0 if y0 >= 0 else -1.0

    xs, ys = [x0], [y0]
    for _ in range(1, NUM_OBSTACLES):
        xs.append(xs[-1] + float(rng.uniform(0.58, 0.74)))
        side = -side
        ys.append(side * float(rng.uniform(0.10, 0.27)))

    n_use = NUM_OBSTACLES if mode == 'slalom_dense' else 3
    for i in range(n_use):
        pos[i] = [xs[i], float(np.clip(ys[i], -0.27, 0.27)), OBS_HALF_Z]
        active[i] = True
    return pos, active

def make_avoid_bank(obstacles_only = False, curriculum = 'auto'):
    if curriculum == 'auto':
        curriculum = 'obstacles' if obstacles_only else 'all'

    open_specs = [('open', 0.05, 0.0), ('open', 0.18, 0.3), ('open', 0.35, 0.6)]
    single_specs = [
        ('single_left', 0.68, 0.2), ('single_center', 0.68, 0.2),
        ('single_right', 0.68, 0.2), ('single_rand', 0.72, 0.5),
    ]
    multi_specs = [
        ('double_lr', 1.05, 0.25), ('double_rl', 1.05, 0.25), ('double_rand', 1.08, 0.5),
        ('slalom_left', 1.38, 0.3), ('slalom_center', 1.38, 0.3), ('slalom_right', 1.38, 0.3),
    ]

    presets = dict(
        open = open_specs,
        slalom = [('single_center', 0.68, 0.25), ('single_rand', 0.72, 0.45)] + multi_specs,
        obstacles = single_specs + multi_specs,
        all = open_specs + single_specs + multi_specs,
    )
    specs = presets.get(curriculum, presets['all'])

    bank = [
        (lambda rng, idx, step, m = m, t = float(t), s = float(s): dict(
            mode = m, target = t, scale = max(0.0, s + float(rng.uniform(-0.05, 0.05)))
        ))
        for m, t, s in specs
    ]
    return bank, specs

# batched vision obstacle-avoidance environment

class MicroduckVisionAvoidEnv:
    autoreset = True
    is_vector = True

    def __init__(
        self,
        num_envs = 512,
        horizon = 350,
        seed = 42,
        sgs_kwargs = None,
        blind = False,
        hide_obstacles_in_vision = False,
        use_vision = True,
        stereo = True,
        stereo_baseline = STEREO_BASELINE,
        obstacles_only = False,
        curriculum = 'auto',
        coop = True,
    ):
        self.num_envs = int(num_envs)
        self.horizon = int(horizon)
        self.max_episode_length = self.horizon
        self.blind = bool(blind)
        self.hide_obstacles_in_vision = bool(hide_obstacles_in_vision)
        self.use_vision = bool(use_vision)
        self.stereo = bool(stereo) and self.use_vision
        self.stereo_baseline = float(stereo_baseline)
        self.num_views = len(STEREO_CAMERAS) if self.stereo else 1
        self.obstacles_only = bool(obstacles_only)
        self.curriculum = curriculum

        self.model = compile_vision_avoid_model(stereo_baseline = self.stereo_baseline)
        self.eng = MicroduckVisionEngine(self.model, nworld = self.num_envs, coop = coop, stereo = self.stereo)

        self.nv = self.model.nv
        self.joint_dim = self.model.nu
        self.action_dim = self.joint_dim + 1   # 14 joint residuals + 1 cpg steering command
        self.single_action_space = SimpleNamespace(
            shape = (self.action_dim,),
            low = np.full(self.action_dim, -1.0, np.float32),
            high = np.full(self.action_dim, 1.0, np.float32),
        )

        # proprio (53d) + 16x16x3 rgb (768d mono or 1536d stereo); zero obstacle or (x, y) coords in proprio

        self.proprio_dim = 3 + 3 + self.joint_dim * 2 + self.action_dim + 4
        self.vision_shape = (STEREO_VISION_SHAPE if self.stereo else VISION_SHAPE) if self.use_vision else None
        self.vision_dim = int(math.prod(self.vision_shape)) if self.vision_shape is not None else 0
        self.obs_dim = self.proprio_dim + self.vision_dim

        stand = self.model.key('STAND')
        self.home_qpos = stand.qpos.copy()
        self.home_ctrl = stand.ctrl.copy()
        self._Riq = quat_to_mat(self.model.body_iquat)

        gid = lambda name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        jid = lambda name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) - 1

        self._foot_geoms = np.array([gid(f'{side}_foot_collision') for side in FEET])
        self._foot_bodies = np.array([self.model.geom_bodyid[g] for g in self._foot_geoms])
        self._non_foot_bodies = np.array([i for i in range(1, self.model.nbody) if i not in self._foot_bodies])
        self._obs_gids = np.array([gid(f'obs_{i}') for i in range(NUM_OBSTACLES)], dtype = np.int64)
        self._wall_gids = np.array([gid('corridor_left'), gid('corridor_right')], dtype = np.int64)

        self.j_l_hy, self.j_r_hy = jid('left_hip_yaw'), jid('right_hip_yaw')
        self.j_l_hr, self.j_r_hr = jid('left_hip_roll'), jid('right_hip_roll')
        self.j_l_hp, self.j_r_hp = jid('left_hip_pitch'), jid('right_hip_pitch')
        self.j_l_kn, self.j_r_kn = jid('left_knee'), jid('right_knee')
        self.j_l_an, self.j_r_an = jid('left_ankle'), jid('right_ankle')
        self.cpg = CPG(freq = CPG_FREQ, dt = STEP_DT)

        # per-env state

        n = self.num_envs
        self._rngs = [np.random.default_rng(seed + i) for i in range(n)]
        self._last_action = np.zeros((n, self.action_dim), np.float64)
        self._ctrl_np = np.tile(self.home_ctrl[None], (n, 1)).astype(np.float32)
        self._steps = np.zeros(n, np.int64)
        self._episodes = np.zeros(n, np.int64)
        self._foot_air = np.zeros((n, NUM_FEET), np.float64)
        self._phi = np.zeros(n, np.float64)
        self._prev_x = np.zeros(n, np.float64)
        self._target = np.full(n, 0.35, np.float64)
        self._mode = ['open'] * n

        self._obs_pos = np.tile(PARKED_OBS_POS[None, None], (n, NUM_OBSTACLES, 1)).astype(np.float32)
        self._obs_active = np.zeros((n, NUM_OBSTACLES), bool)
        self._obs_cleared = np.zeros((n, NUM_OBSTACLES), bool)
        self._crashed = np.zeros(n, bool)

        self._obs = np.zeros((n, self.obs_dim), np.float32)
        rgb_shape = (n, self.num_views, VISION_H, VISION_W, VISION_C) if self.stereo else (n, VISION_H, VISION_W, VISION_C)
        self._last_rgb = np.zeros(rgb_shape, np.float32)
        self._active = np.arange(n, dtype = np.int64)
        self._pending_resets: dict[int, dict] = {}

        self._ep_lengths = deque(maxlen = 4096)
        self._ep_successes = deque(maxlen = 4096)
        self._ep_crashes = deque(maxlen = 4096)
        self._ep_cleared = deque(maxlen = 4096)

        init_mode = 'double_rand' if curriculum == 'slalom' else ('single_rand' if obstacles_only else 'open')
        init_tgt = 1.05 if curriculum == 'slalom' else (0.68 if obstacles_only else 0.25)
        self._apply_specs(np.arange(n, dtype = np.int64), [dict(mode = init_mode, target = init_tgt, scale = 0.0)] * n)

        # sgs curriculum wrapper

        bank, self.bank_specs = make_avoid_bank(obstacles_only = obstacles_only, curriculum = curriculum)
        sgs_cfg = dict(target = 0.66, kappa = 5.0, eps = 1e-5, window = 100, temperature = 2.0, uniform_prob = 0.25, log_every = 128, seed = seed)
        sgs_cfg.update(sgs_kwargs or {})
        self.sgs = SuccessGuidedSamplingWrapper(self, reset_configs = bank, success_fn = self._success, **sgs_cfg)

    def _cpg_and_steer_waveform(self, phi, steps, steer):
        ramp = np.minimum(1.0, steps.astype(np.float64) * STEP_DT * CPG_FREQ / CPG_RAMP_CYCLES)
        sw = FORCED_SWING * ramp
        kn, an, rl = sw * CPG_KNEE_SCALE, sw * CPG_ANKLE_SCALE, CPG_ROLL_AMP * ramp

        sL, sR, sRoll = np.sin(phi), np.sin(phi + np.pi), np.sin(phi + 0.5 * np.pi)
        wave = np.zeros((len(phi), self.joint_dim), dtype = np.float64)
        wave[:, self.j_l_hp] = -sw * sL - STEER_HIP_PITCH_GAIN * steer * ramp
        wave[:, self.j_r_hp] = sw * sR - STEER_HIP_PITCH_GAIN * steer * ramp
        wave[:, self.j_l_kn] = kn * np.maximum(0.0, sL)
        wave[:, self.j_r_kn] = -kn * np.maximum(0.0, sR)
        wave[:, self.j_l_an] = an * sL
        wave[:, self.j_r_an] = -an * sR
        wave[:, self.j_l_hr] = -rl * sRoll + STEER_HIP_ROLL_GAIN * steer * ramp
        wave[:, self.j_r_hr] = -rl * sRoll + STEER_HIP_ROLL_GAIN * steer * ramp
        wave[:, self.j_l_hy] = -STEER_HIP_YAW_GAIN * steer * ramp * sL
        wave[:, self.j_r_hy] = -STEER_HIP_YAW_GAIN * steer * ramp * sL
        return wave

    def _object_velocity(self, cvel, xipos, subtree_com, xmat, body, local):
        ang = cvel[:, body, :3]
        lin = cvel[:, body, 3:] + np.cross(ang, xipos[:, body] - subtree_com[:, int(self.model.body_rootid[body])])
        if local:
            ximat = np.einsum('kij,jl->kil', xmat[:, body], self._Riq[body])
            ang = matmul33(np.swapaxes(ximat, -1, -2), ang)
            lin = matmul33(np.swapaxes(ximat, -1, -2), lin)
        return ang, lin

    def _pack_obs(self, qpos, qvel, xmat_trunk, ang_local, last_action, yaw, phi, rgb_hwc):
        g = -matmul33(np.swapaxes(xmat_trunk, -1, -2), np.broadcast_to(WORLD_UP, (len(qpos), 3)))
        proprio = np.concatenate([
            g,
            ang_local,
            qpos[:, FREE_QPOS_DIM:] - self.home_qpos[FREE_QPOS_DIM:],
            qvel[:, FREE_QVEL_DIM:],
            last_action,
            np.stack([np.sin(yaw), np.cos(yaw)], axis = -1),
            np.stack([np.sin(phi), np.cos(phi)], axis = -1),
        ], axis = -1).astype(np.float32)

        if not self.use_vision:
            return proprio

        if self.blind:
            vis = np.full((len(qpos), self.vision_dim), 0.5, dtype = np.float32)
        else:
            pattern = 'b v h w c -> b (v c h w)' if self.stereo else 'b h w c -> b (c h w)'
            vis = rearrange(rgb_hwc, pattern).astype(np.float32)

        return np.concatenate([proprio, vis], axis = -1)

    def _apply_specs(self, rows, specs, custom_obstacles = None):
        rows = np.asarray(rows, np.int64).reshape(-1)
        k = len(rows)
        qpos_b = np.zeros((k, self.model.nq), np.float64)
        qvel_b = np.zeros((k, self.model.nv), np.float64)
        obs_pos_b = np.zeros((k, NUM_OBSTACLES, 3), np.float32)

        for local_i, (i, st) in enumerate(zip(rows, specs)):
            rng = self._rngs[int(i)]
            sc, mode, tgt = float(st.get('scale', 0.0)), str(st.get('mode', 'open')), float(st.get('target', 0.35))

            q = self.home_qpos.copy()
            q[2] += sc * rng.uniform(*RESET_Z_RANGE)
            q[FREE_QPOS_DIM:] += sc * rng.uniform(-RESET_JOINT_NOISE, RESET_JOINT_NOISE, size = self.joint_dim)
            qpos_b[local_i] = q
            qvel_b[local_i] = sc * rng.uniform(-RESET_VEL_NOISE, RESET_VEL_NOISE, size = self.nv)

            op, oa = custom_obstacles[local_i] if custom_obstacles is not None else sample_obstacle_layout(rng, mode)
            obs_pos_b[local_i] = op

            self._last_action[i] = 0.0
            self._steps[i] = 0
            self._foot_air[i] = 0.0
            self._phi[i] = 0.0
            self._prev_x[i] = float(q[0])
            self._target[i], self._mode[i] = tgt, mode
            self._obs_pos[i], self._obs_active[i] = op, oa
            self._obs_cleared[i] = False
            self._crashed[i] = False
            self._episodes[i] += 1

        self.eng.set_rows_batch(rows, qpos_b, qvel_b)
        self.eng.set_obstacles(rows, self._obs_gids, obs_pos_b)
        self.eng.forward()

        if self.use_vision:
            rend = self.eng.no_obs_renderer if self.hide_obstacles_in_vision else self.eng.renderer
            rgb_all = rend.render(self.eng)
            mx.eval(self.eng.xpos, self.eng.xmat, self.eng.cvel, self.eng.xipos, self.eng.subtree_com, rgb_all)
            rgb_np = np.asarray(rgb_all)[rows]
            self._last_rgb[rows] = rgb_np
        else:
            mx.eval(self.eng.xpos, self.eng.xmat, self.eng.cvel, self.eng.xipos, self.eng.subtree_com)
            rgb_np = None

        xmat = np.asarray(self.eng.xmat)[rows].astype(np.float64).reshape(k, self.model.nbody, 3, 3)
        cvel = np.asarray(self.eng.cvel)[rows].astype(np.float64)
        xipos = np.asarray(self.eng.xipos)[rows].astype(np.float64)
        subtree_com = np.asarray(self.eng.subtree_com)[rows].astype(np.float64)
        ang_local, _ = self._object_velocity(cvel, xipos, subtree_com, xmat, TRUNK_BODY, local = True)
        yaw = quat_yaw(qpos_b[:, QUAT_OFFSET:QUAT_OFFSET + 4])

        self._obs[rows] = self._pack_obs(
            qpos_b, qvel_b, xmat[:, TRUNK_BODY], ang_local,
            self._last_action[rows], yaw, self._phi[rows], rgb_np,
        )

    def _success(self, obs, reward, terminated, truncated, info):
        return info.get('episode_success', np.zeros(self.num_envs, bool))

    # gym / sgs api

    def reset(self, **kwargs):
        states = (kwargs.get('options') or {}).get('reset_to_state')
        if states is None:
            self._apply_specs(np.arange(self.num_envs, dtype = np.int64), [dict(mode = 'open', target = 0.35, scale = 0.3)] * self.num_envs)
        else:
            if isinstance(states, dict):
                states = [states] * self.num_envs
            rows = [i for i, st in enumerate(states) if st is not None]
            if rows:
                self._apply_specs(rows, [states[i] for i in rows])
        return self._obs.copy(), {}

    def reset_at(self, i, options = None):
        # stage reset on cpu; flushed in one batched gpu forward+render
        st = (options or {}).get('reset_to_state')
        if st is not None:
            self._pending_resets[int(i)] = st
        return self._obs[int(i)].copy(), {}

    def _flush_pending_resets(self):
        if not self._pending_resets:
            return
        rows = np.fromiter(self._pending_resets.keys(), dtype = np.int64)
        specs = [self._pending_resets[int(r)] for r in rows]
        self._pending_resets.clear()
        self._apply_specs(rows, specs)

    def step_inner(self, actions, rows):
        rows = np.asarray(rows, np.int64).reshape(-1)
        k = len(rows)

        idle = np.setdiff1d(np.arange(self.num_envs, dtype = np.int64), rows) if k < self.num_envs else np.empty(0, np.int64)
        keep = self.eng.snapshot_rows(idle) if len(idle) else None

        a = np.asarray(actions, np.float32).reshape(k, self.action_dim)
        a = np.nan_to_num(rescale_from_to(a, to_range = ACTION_INTERFACE_RANGE), nan = 0.0, posinf = 0.0, neginf = 0.0)
        a_eff = np.clip(a, *POLICY_RANGE)
        prev_eff = np.clip(self._last_action[rows], *POLICY_RANGE)

        joint_act, steer = a_eff[:, :self.joint_dim], a_eff[:, self.joint_dim]
        action_rate = ((joint_act - prev_eff[:, :self.joint_dim]) ** 2).mean(axis = 1)
        steer_rate = (steer - prev_eff[:, self.joint_dim]) ** 2

        phi, steps = self._phi[rows], self._steps[rows]
        ctrl = self.home_ctrl[None] + ACTION_SCALE[None] * joint_act + self._cpg_and_steer_waveform(phi, steps, steer)
        phi_next = self.cpg.advance(phi).numpy()

        self._ctrl_np[rows] = ctrl.astype(np.float32)
        self.eng.set_ctrl(self._ctrl_np)
        self.eng.step(substeps = N_SUBSTEPS)
        self.eng.forward()

        if self.use_vision:
            rend = self.eng.no_obs_renderer if self.hide_obstacles_in_vision else self.eng.renderer
            rgb_mx = rend.render(self.eng)
            self.eng.sync_all(rgb_mx)
        else:
            rgb_mx = None
            self.eng.sync_all()

        if keep is not None:
            self.eng.restore_rows(idle, *keep)

        qpos = np.asarray(self.eng.qpos)[rows].astype(np.float64)
        qvel = np.asarray(self.eng.qvel)[rows].astype(np.float64)
        xmat = np.asarray(self.eng.xmat)[rows].astype(np.float64).reshape(k, self.model.nbody, 3, 3)
        xpos = np.asarray(self.eng.xpos)[rows].astype(np.float64)
        cvel = np.asarray(self.eng.cvel)[rows].astype(np.float64)
        xipos = np.asarray(self.eng.xipos)[rows].astype(np.float64)
        cinert = np.asarray(self.eng.cinert)[rows].astype(np.float64)
        subtree_com = np.asarray(self.eng.subtree_com)[rows].astype(np.float64)
        geom_xpos = np.asarray(self.eng.geom_xpos)[rows].astype(np.float64)

        rgb_np = np.asarray(rgb_mx)[rows] if self.use_vision else None
        if rgb_np is not None:
            self._last_rgb[rows] = rgb_np

        self._steps[rows] = steps + 1
        self._last_action[rows] = a
        self._phi[rows] = phi_next

        xmat_trunk = xmat[:, TRUNK_BODY]
        ang_local, _ = self._object_velocity(cvel, xipos, subtree_com, xmat, TRUNK_BODY, local = True)
        _, lin_world = self._object_velocity(cvel, xipos, subtree_com, xmat, TRUNK_BODY, local = False)

        yaw = quat_yaw(qpos[:, QUAT_OFFSET:QUAT_OFFSET + 4])
        x, y = qpos[:, 0], qpos[:, 1]
        dx = x - self._prev_x[rows]
        self._prev_x[rows] = x

        uprightness = xmat_trunk[:, 2, 2]
        trunk_h = xpos[:, TRUNK_BODY, 2]
        finite = np.isfinite(qpos).all(axis = 1) & np.isfinite(qvel).all(axis = 1)
        floor_clip = np.maximum(0.0, -xpos[:, self._non_foot_bodies, 2].min(axis = 1))

        # obstacle box sdf & collision check

        obs_xy, obs_act = self._obs_pos[rows, :, :2], self._obs_active[rows]
        delta_xy = np.abs(qpos[:, None, :2] - obs_xy) - np.array([OBS_HALF_X, OBS_HALF_Y])[None, None, :]
        box_dist = np.hypot(np.maximum(delta_xy[..., 0], 0.0), np.maximum(delta_xy[..., 1], 0.0))
        min_obs_dist = np.where(obs_act, box_dist, 10.0).min(axis = 1)

        obs_hit = self.eng.obstacle_contacts(self._obs_gids)[rows] | (min_obs_dist < OBS_COLLIDE_CLEAR)
        wall_hit = (np.abs(y) > (CORRIDOR_HALF_W - CORRIDOR_MARGIN)) | self.eng.obstacle_contacts(self._wall_gids)[rows]
        fell = (uprightness < MIN_UPRIGHTNESS) | (trunk_h < MIN_TRUNK_Z) | (floor_clip > 0.02)
        bad = ~finite
        terminated = fell | obs_hit | wall_hit | bad
        truncated = ((steps + 1) >= self.horizon) & ~terminated

        self._crashed[rows] |= obs_hit | wall_hit

        # cleared obstacle milestones

        is_upright = (uprightness >= 0.80) & (trunk_h >= 0.090) & ~terminated
        newly_cleared = obs_act & ~self._obs_cleared[rows] & (x[:, None] > (obs_xy[:, :, 0] + OBS_HALF_X + 0.05)) & is_upright[:, None]
        self._obs_cleared[rows] |= newly_cleared

        # rewards

        speed_fwd = np.clip(lin_world[:, 0], -0.1, 0.35)
        stance_gate = np.clip((uprightness - 0.55) / 0.30, 0.0, 1.0)
        q_err = qpos[:, FREE_QPOS_DIM:] - self.home_qpos[FREE_QPOS_DIM:]

        reward = np.zeros(k, dtype = np.float64)
        reward += np.where(floor_clip > 0.0, FLOOR_CLIP_PENALTY * floor_clip * 100.0, 0.0)
        reward += PROGRESS_WEIGHT * np.clip(dx / STEP_DT, -0.15, 0.40) * stance_gate
        reward += SPEED_TRACK_WEIGHT * np.exp(-((speed_fwd - TARGET_SPEED) ** 2) / SPEED_TRACK_STD) * stance_gate
        reward += UPRIGHT_WEIGHT * np.exp(-((1.0 - uprightness) ** 2) / UPRIGHT_STD)
        reward += POSE_WEIGHT * np.exp(-((q_err[:, LEG_MASK] / (POSE_STDS[LEG_MASK] * 1.4)) ** 2).mean(axis = 1))
        reward += HEAD_STAB_WEIGHT * np.exp(-((q_err[:, HEAD_MASK] / POSE_STDS[HEAD_MASK]) ** 2).mean(axis = 1))
        reward += HEADING_PENALTY_WEIGHT * (np.maximum(0.0, np.abs(yaw) - math.radians(50.0)) ** 2)

        obs_prox = np.clip((OBS_COLLIDE_CLEAR + OBS_PROX_MARGIN - min_obs_dist) / OBS_PROX_MARGIN, 0.0, 1.0)
        wall_prox = np.clip((0.12 - (CORRIDOR_HALF_W - CORRIDOR_MARGIN - np.abs(y))) / 0.12, 0.0, 1.0)
        reward += OBS_PROX_WEIGHT * (obs_prox ** 2) + WALL_PROX_WEIGHT * (wall_prox ** 2)
        reward += OBS_CLEARED_BONUS * newly_cleared.sum(axis = 1)
        reward += np.where(obs_hit, OBS_COLLISION_PENALTY, 0.0)
        reward += np.where(wall_hit & ~obs_hit, WALL_COLLISION_PENALTY, 0.0)

        # gait quality shaping

        foot_contact = self.eng.foot_contacts(self._foot_geoms)[rows]
        air = np.where(is_upright[:, None], np.where(foot_contact, 0.0, self._foot_air[rows] + 1.0), 0.0)
        self._foot_air[rows] = air
        air_time = air * STEP_DT
        ramp_ep = np.minimum(1.0, self._episodes[rows] / AIR_TIME_RAMP_EPISODES)
        reward += np.where(is_upright, AIR_TIME_WEIGHT * ramp_ep * ((air_time > AIR_TIME_MIN) & (air_time < AIR_TIME_MAX)).sum(axis = 1), 0.0)

        foot_h = geom_xpos[:, self._foot_geoms, 2]
        reward += np.where(is_upright, FOOT_HEIGHT_WEIGHT * np.clip((foot_h - FOOT_HEIGHT_CLEAR) / FOOT_HEIGHT_CAP, 0.0, 1.0).sum(axis = 1), 0.0)
        reward += ACTION_RATE_WEIGHT * action_rate + STEER_RATE_WEIGHT * steer_rate
        reward += BODY_ANG_VEL_WEIGHT * (ang_local ** 2).sum(axis = 1)

        ic = cinert[:, TRUNK_BODY, :6]
        inertia = np.stack([
            np.stack([ic[:, 0], ic[:, 3], ic[:, 4]], -1),
            np.stack([ic[:, 3], ic[:, 1], ic[:, 5]], -1),
            np.stack([ic[:, 4], ic[:, 5], ic[:, 2]], -1),
        ], -2)
        angmom = np.einsum('kij,kj->ki', inertia, ang_local)
        reward += ANGULAR_MOMENTUM_WEIGHT * (angmom ** 2).sum(axis = 1)

        slip = sum(
            (lambda v: v[:, 0] ** 2 + v[:, 1] ** 2)(self._object_velocity(cvel, xipos, subtree_com, xmat, int(b), local = False)[1])
            for b in self._foot_bodies
        )
        reward += FOOT_SLIP_WEIGHT * slip
        reward += FOOT_CLEARANCE_WEIGHT * np.clip((FOOT_CLEARANCE_TARGET - foot_h) / FOOT_CLEARANCE_TARGET, 0.0, 1.0).mean(axis = 1)

        obs = self._pack_obs(qpos, qvel, xmat_trunk, ang_local, a, yaw, phi_next, rgb_np)
        if bad.any():
            obs = np.where(bad[:, None], 0.0, obs).astype(np.float32)
            reward = np.where(bad, NAN_PENALTY, reward)
        self._obs[rows] = obs

        n_cleared = self._obs_cleared[rows].sum(axis = 1)
        success_rows = (terminated | truncated) & ~self._crashed[rows] & ~bad & (x >= self._target[rows]) & (n_cleared >= np.minimum(obs_act.sum(axis = 1), 1))

        return (
            obs,
            reward.astype(np.float32),
            terminated,
            np.where(bad, False, truncated),
            dict(
                success = success_rows, crashed = obs_hit | wall_hit,
                obs_hit = obs_hit, wall_hit = wall_hit, cleared = n_cleared,
                x = x, y = y, yaw = yaw, uprightness = uprightness, min_obs_dist = min_obs_dist,
            ),
        )

    def step(self, actions):
        rows = np.asarray(self._active, dtype = np.int64).reshape(-1)
        actions = np.asarray(actions, np.float32)
        if actions.ndim == 1:
            actions = actions[None]
        acts = actions[rows] if actions.shape[0] == self.num_envs else actions.reshape(len(rows), self.action_dim)

        _, rew_r, term_r, trunc_r, meta = self.step_inner(acts, rows)
        done_r = term_r | trunc_r
        for j in np.flatnonzero(done_r):
            self._ep_lengths.append(int(self._steps[rows[j]]))
            self._ep_successes.append(int(meta['success'][j]))
            self._ep_crashes.append(int(meta['crashed'][j]))
            self._ep_cleared.append(int(meta['cleared'][j]))

        reward = np.zeros(self.num_envs, np.float32); reward[rows] = rew_r
        term = np.zeros(self.num_envs, bool); term[rows] = term_r
        trunc = np.zeros(self.num_envs, bool); trunc[rows] = trunc_r
        done = np.zeros(self.num_envs, bool); done[rows] = done_r
        success = np.zeros(self.num_envs, bool); success[rows] = meta['success']

        return self._obs.copy(), reward, term, trunc, dict(episode_done = done, episode_success = success)

    # epo interface

    def reset_one(self, worker, seed = None):
        self._flush_pending_resets()
        return self._obs[int(worker)].copy(), {}

    def step_batch(self, actions, worker_ids = None):
        self._flush_pending_resets()
        self._active = np.arange(self.num_envs, dtype = np.int64) if worker_ids is None else np.asarray(list(worker_ids), np.int64)
        full = np.zeros((self.num_envs, self.action_dim), np.float32)
        full[self._active] = np.asarray(actions, np.float32).reshape(len(self._active), self.action_dim)
        _, reward, terminated, truncated, info = self.sgs.step(full)
        self._flush_pending_resets()
        rows = self._active
        return self._obs.copy(), reward[rows], terminated[rows], truncated[rows], info

    def close(self):
        pass

    @property
    def ep_stats(self):
        if not self._ep_lengths:
            return dict(ep_steps = float(self.horizon), ep_success = 0.0, ep_crash = 0.0, ep_cleared = 0.0)
        return dict(
            ep_steps = float(np.mean(self._ep_lengths)),
            ep_success = float(np.mean(self._ep_successes)),
            ep_crash = float(np.mean(self._ep_crashes)),
            ep_cleared = float(np.mean(self._ep_cleared)),
        )

# proprio + VisionSimba encoder (from x-mlps-pytorch)

class ProprioVisionEncoder(Module):
    def __init__(self, dim_state, dim, vision_shape = STEREO_VISION_SHAPE, vision_kwargs = dict()):
        super().__init__()
        *maybe_v, c, h, w = map(int, vision_shape)
        assert len(maybe_v) <= 1
        self.num_views = maybe_v[0] if maybe_v else 1
        self.vision_shape = (*maybe_v, c, h, w)

        self.dim_vision = int(math.prod(self.vision_shape))
        self.dim_proprio = dim_state - self.dim_vision
        assert self.dim_proprio >= 0

        vkw = dict(vision_kwargs)
        self.fusion = vkw.pop('fusion', 'concat')
        assert self.fusion in ('concat', 'residual')
        vkw.setdefault('num_views', self.num_views)

        self.vision_encoder = VisionSimba(
            channels = c,
            dim_out = dim,
            image_size = (h, w),
            **vkw
        )
        assert not (self.num_views > 1 and self.vision_encoder.combine_views == 'stack')
        vision_dim = self.vision_encoder.dim_out

        if self.dim_proprio > 0:
            self.proprio_encoder = Sequential(Linear(self.dim_proprio, dim), nn.SiLU())
            self.vision_norm = RMSNorm(vision_dim)

            if self.fusion == 'concat':
                self.proprio_norm = RMSNorm(dim)
                self.fuse = Sequential(Linear(dim + vision_dim, dim), nn.SiLU())
            else:
                self.proprio_norm = None
                self.fuse = Linear(vision_dim, dim, bias = False)
                nn.init.normal_(self.fuse.weight, std = 0.02 * math.sqrt(dim / vision_dim))
        else:
            self.proprio_encoder = None
            self.vision_proj = Linear(vision_dim, dim) if vision_dim != dim else nn.Identity()

    def _encode_vision(self, vision):
        if vision.shape[-1] == self.dim_vision:
            vision = vision.unflatten(-1, self.vision_shape)
        return self.vision_encoder(vision * 2. - 1.)

    def forward(self, state):
        if self.dim_proprio == 0:
            return self.vision_proj(self._encode_vision(state))

        proprio, vision = state[..., :self.dim_proprio], state[..., self.dim_proprio:]
        p_raw = self.proprio_encoder(proprio)
        v = self.vision_norm(self._encode_vision(vision))

        if self.fusion == 'residual':
            return p_raw + self.fuse(v)

        return self.fuse(cat((self.proprio_norm(p_raw), v), dim = -1))

# agent factory & checkpoints

def resolve_device(device = 'auto'):
    if device == 'auto':
        return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    return torch.device(device)

def make_vision_kwargs(
    coord_conv = False,
    vision_fusion = 'concat',
    pool_weight = None,
    stereo = True,
    stereo_share_params = True,
    stereo_combine = 'concat',
    stereo_view_embed = 'add',
):
    kw = dict(
        fusion = vision_fusion,
        dim = 32,
        depth = 2,
        expansion_factor = 2.0,
        dim_proj = 16,
        coord_conv = coord_conv,
        pool_weight = pool_weight,
    )
    if stereo:
        assert stereo_combine in ('concat', 'mean', 'sum', 'attn')
        kw.update(
            num_views = len(STEREO_CAMERAS),
            share_params = bool(stereo_share_params),
            combine_views = stereo_combine,
            view_embed_mode = stereo_view_embed,
        )
    return kw

def build_vision_agent(
    obs_dim,
    action_dim,
    *,
    num_latents = 16,
    dim_latent = 16,
    latent_mode = 'gene_pool',
    actor_dim = 128,
    actor_mlp_depth = 2,
    critic_dim = 128,
    critic_mlp_depth = 2,
    vision_shape = STEREO_VISION_SHAPE,
    vision_kwargs = dict(),
    agent_kwargs = dict(),
):
    actor = Actor(
        dim_state = obs_dim, num_actions = action_dim, dim = actor_dim, mlp_depth = actor_mlp_depth,
        dim_latent = dim_latent, action_is_continuous = True, beta_kwargs = dict(overshoot = 0.1),
    )
    critic = Critic(
        dim_state = obs_dim, dim = critic_dim, mlp_depth = critic_mlp_depth,
        dim_latent = dim_latent, use_regression = True,
    )

    if vision_shape is not None:
        actor.init_layer = ProprioVisionEncoder(obs_dim, actor_dim, vision_shape, vision_kwargs)
        critic.init_layer = ProprioVisionEncoder(obs_dim, critic_dim, vision_shape, vision_kwargs)

    pool = LatentGenePool(
        num_latents = num_latents, dim_latent = dim_latent,
        frac_natural_selected = 0.5, frac_tournaments = 0.5, frac_elitism = 0.25, frozen_latents = True,
    ) if latent_mode == 'gene_pool' else None

    defaults = dict(
        use_critic_ema = False,
        clip_value = False,
        wrap_with_accelerate = False,
        use_diversity_discr = False,
        quiet = True,
    )
    defaults.update(agent_kwargs)

    return Agent(
        actor = actor,
        critic = critic,
        latent_gene_pool = pool,
        latent_mode = latent_mode,
        num_latents = num_latents,
        **defaults,
    )

def init_agent(agent, resume_from = '', init_from_proprio = ''):
    if resume_from:
        pkg = torch.load(str(resume_from), map_location = 'cpu', weights_only = True)
        agent.unwrap_model(agent.actor).load_state_dict(pkg['actor'])
        if pkg.get('critic') is not None:
            agent.unwrap_model(agent.critic).load_state_dict(pkg['critic'])
        if pkg.get('latents') is not None and agent.has_latent_genes:
            agent.unwrap_model(agent.latent_gene_pool).load_state_dict(pkg['latents'])
        return f'resumed from {resume_from}'

    if init_from_proprio:
        pkg = torch.load(str(init_from_proprio), map_location = 'cpu', weights_only = True)
        for mod_name in ('actor', 'critic'):
            src = pkg.get(mod_name)
            if src is None:
                continue
            mod = agent.unwrap_model(getattr(agent, mod_name))
            dst = mod.state_dict()
            for k, v in src.items():
                tk = k.replace('init_layer.0.', 'init_layer.proprio_encoder.0.') if k.startswith('init_layer.0.') else k
                if tk in dst and dst[tk].shape == v.shape:
                    dst[tk] = v
            mod.load_state_dict(dst)
        if pkg.get('latents') is not None and agent.has_latent_genes:
            agent.unwrap_model(agent.latent_gene_pool).load_state_dict(pkg['latents'])
        return f'warm-started proprio gait from {init_from_proprio}'

    for m in agent.unwrap_model(agent.actor).to_out.modules():
        if isinstance(m, Linear):
            nn.init.zeros_(m.weight)
    return 'fresh (zeroed action head)'

def save_checkpoint(agent, path, *, obs_dim, vision_shape, vision_kwargs, best_latent, stereo_baseline = STEREO_BASELINE):
    agent.save(path, overwrite = True)
    pkg = torch.load(str(path), map_location = 'cpu', weights_only = True)
    pkg.update(
        dim_state = int(obs_dim),
        vision_shape = list(vision_shape) if vision_shape is not None else None,
        vision_kwargs = dict(vision_kwargs),
        best_latent = int(best_latent),
        stereo_baseline = float(stereo_baseline),
    )
    torch.save(pkg, str(path))

def load_vision_agent(checkpoint, device = 'auto'):
    pkg = torch.load(str(checkpoint), map_location = 'cpu', weights_only = True)
    obs_dim = int(pkg['dim_state'])
    num_actions = int(pkg['actor']['to_out.1.weight'].shape[0]) // 2
    raw_vs = pkg.get('vision_shape', None)

    agent = build_vision_agent(
        obs_dim, num_actions,
        num_latents = int(pkg.get('num_latents', 16)),
        dim_latent = int(pkg.get('dim_latent', 16)),
        latent_mode = pkg.get('latent_mode', 'gene_pool'),
        vision_shape = tuple(raw_vs) if raw_vs is not None else None,
        vision_kwargs = pkg.get('vision_kwargs') or make_vision_kwargs(),
    )
    agent.unwrap_model(agent.actor).load_state_dict(pkg['actor'])
    agent.unwrap_model(agent.critic).load_state_dict(pkg['critic'])
    if pkg.get('latents') is not None and agent.has_latent_genes:
        agent.unwrap_model(agent.latent_gene_pool).load_state_dict(pkg['latents'])
    agent.to(resolve_device(device))
    agent.eval()
    return agent, pkg

# paired vision vs blinded ablation evaluator

def make_eval_suite(n_per_group = 16, seed = 2026):
    rng = np.random.default_rng(seed)
    specs, obstacles, labels = [], [], []
    for mode in ('single_left', 'single_right', 'single_center', 'slalom_rand'):
        for _ in range(n_per_group):
            specs.append(dict(mode = mode, target = 0.72 if mode.startswith('single') else 1.40, scale = 0.1))
            obstacles.append(sample_obstacle_layout(rng, mode))
            labels.append(mode)
    return specs, obstacles, labels

@torch.no_grad()
def evaluate_avoidance(
    env,
    agent,
    *,
    n_per_group = 16,
    horizon = 350,
    latent_id = 0,
    latent = None,
    blind = False,
    hide_obstacles_in_vision = False,
    seed = 2026,
):
    specs, obstacles, labels = make_eval_suite(n_per_group = n_per_group, seed = seed)
    n = min(len(specs), env.num_envs)
    specs, obstacles, labels = specs[:n], obstacles[:n], labels[:n]
    rows = np.arange(n, dtype = np.int64)

    prev_blind, prev_hide = env.blind, env.hide_obstacles_in_vision
    env.blind, env.hide_obstacles_in_vision = bool(blind), bool(hide_obstacles_in_vision)
    env._apply_specs(rows, specs, custom_obstacles = obstacles)

    alive = np.ones(n, bool)
    x_end = np.zeros(n)
    y_at_obs0 = np.full(n, np.nan)
    obs0_x = np.array([obstacles[i][0][0, 0] for i in range(n)])
    obs_hit = np.zeros(n, bool)
    wall_hit = np.zeros(n, bool)
    fell = np.zeros(n, bool)
    cleared = np.zeros(n, np.int64)
    surv_steps = np.zeros(n, np.int64)

    if latent is not None:
        latent = torch.as_tensor(latent, dtype = torch.float32, device = agent.device)
        latent = latent.expand(n, -1) if latent.ndim == 1 else latent[:n]

    agent.eval()
    for _ in range(horizon):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break

        state = torch.from_numpy(np.ascontiguousarray(env._obs[idx])).float().to(agent.device)
        lat_b = latent[idx] if latent is not None else None
        action = agent.get_actor_actions(state, latent_id = latent_id, latent = lat_b, sample = False, use_unwrapped_model = True)
        _, _, term, trunc, meta = env.step_inner(action.cpu().numpy(), idx)

        x_now, y_now = meta['x'], meta['y']
        x_end[idx] = x_now
        passed0 = np.isnan(y_at_obs0[idx]) & (x_now >= obs0_x[idx])
        y_at_obs0[idx[passed0]] = y_now[passed0]

        obs_hit[idx] |= meta['obs_hit']
        wall_hit[idx] |= meta['wall_hit']
        cleared[idx] = np.maximum(cleared[idx], meta['cleared'])
        surv_steps[idx] += 1

        done = term | trunc
        fell[idx[done]] = term[done] & ~(meta['obs_hit'][done] | meta['wall_hit'][done])
        alive[idx[done]] = False

    still_nan = np.isnan(y_at_obs0)
    y_at_obs0[still_nan] = np.asarray(env.eng.qpos)[rows[still_nan], 1]

    env.blind, env.hide_obstacles_in_vision = prev_blind, prev_hide
    agent.train()

    lbl = np.array(labels)
    left_m, right_m, center_m, slalom_m = lbl == 'single_left', lbl == 'single_right', lbl == 'single_center', lbl == 'slalom_rand'
    y_left = float(y_at_obs0[left_m].mean()) if left_m.any() else 0.0
    y_right = float(y_at_obs0[right_m].mean()) if right_m.any() else 0.0

    return dict(
        x = float(x_end.mean()),
        cleared = float(cleared.mean()),
        pass_rate = float((cleared >= 1).mean()),
        obs_crash = float(obs_hit.mean()),
        wall_crash = float(wall_hit.mean()),
        fall_rate = float(fell.mean()),
        surv = float(surv_steps.mean() / horizon),
        steer_sep = float(y_right - y_left),
        y_when_obs_left = y_left,
        y_when_obs_right = y_right,
        left_pass = float((cleared[left_m] >= 1).mean()) if left_m.any() else 0.0,
        right_pass = float((cleared[right_m] >= 1).mean()) if right_m.any() else 0.0,
        center_pass = float((cleared[center_m] >= 1).mean()) if center_m.any() else 0.0,
        slalom_cleared = float(cleared[slalom_m].mean()) if slalom_m.any() else 0.0,
    )

# composite video & storyboard renderer

def draw_text(img, text, xy, color = (240, 245, 250)):
    pil = Image.fromarray(img)
    ImageDraw.Draw(pil).text(xy, text, fill = color)
    img[:] = np.asarray(pil)

def render_topdown_minimap(size, trail_xy, duck_x, duck_y, duck_yaw, obs_pos, obs_active, crashed):
    canvas = np.full((size, size, 3), (20, 27, 36), dtype = np.uint8)
    x_min, x_max, y_span = -0.15, 2.05, 0.65

    def to_px(wx, wy):
        py = int(round((1.0 - (wx - x_min) / (x_max - x_min)) * (size - 1)))
        px = int(round((0.5 - wy / (2.0 * y_span)) * (size - 1)))
        return px, py

    for gx in np.arange(0.0, 2.1, 0.25):
        _, py = to_px(gx, 0.0)
        if 0 <= py < size:
            canvas[py, :] = (32, 42, 56)

    for sy in (-CORRIDOR_HALF_W, CORRIDOR_HALF_W):
        px, _ = to_px(0.0, sy)
        canvas[:, max(0, px - 2):min(size, px + 3)] = (30, 185, 230)

    for i in range(NUM_OBSTACLES):
        if not obs_active[i]:
            continue
        ox, oy = float(obs_pos[i, 0]), float(obs_pos[i, 1])
        px1, py2 = to_px(ox - OBS_HALF_X, oy + OBS_HALF_Y)
        px2, py1 = to_px(ox + OBS_HALF_X, oy - OBS_HALF_Y)
        col = tuple(int(c * 255) for c in OBS_COLORS[i % len(OBS_COLORS)][:3])
        canvas[max(0, py1):min(size, py2 + 1), max(0, px1):min(size, px2 + 1)] = col

    for tx, ty in trail_xy:
        px, py = to_px(tx, ty)
        if 1 <= px < size - 1 and 1 <= py < size - 1:
            canvas[py - 1:py + 2, px - 1:px + 2] = (90, 240, 130)

    dpx, dpy = to_px(duck_x, duck_y)
    dcol = (255, 70, 70) if crashed else (255, 225, 65)
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if dx * dx + dy * dy <= 16 and 0 <= dpx + dx < size and 0 <= dpy + dy < size:
                canvas[dpy + dy, dpx + dx] = dcol

    npx, npy = to_px(duck_x + 0.14 * math.cos(duck_yaw), duck_y + 0.14 * math.sin(duck_yaw))
    for t in np.linspace(0.0, 1.0, 12):
        xx, yy = int(round(dpx + t * (npx - dpx))), int(round(dpy + t * (npy - dpy)))
        if 0 <= xx < size and 0 <= yy < size:
            canvas[max(0, yy - 1):min(size, yy + 2), max(0, xx - 1):min(size, xx + 2)] = (255, 255, 255)

    return canvas

def upscale_pixel_grid(rgb, tile_size, blind = False):
    u8 = np.full((VISION_H, VISION_W, 3), 128, dtype = np.uint8) if blind else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    scale = tile_size // VISION_H
    up = np.repeat(np.repeat(u8, scale, axis = 0), scale, axis = 1)
    up[::scale, :, :] = (up[::scale, :, :].astype(np.int32) * 78 // 100).astype(np.uint8)
    up[:, ::scale, :] = (up[:, ::scale, :].astype(np.int32) * 78 // 100).astype(np.uint8)
    return up

def compose_frame(chase_rgb, head_hr_rgb, eye_rgb, minimap_rgb, *, title, duck_x, steer_val, cleared, crashed, blind = False, hide_obstacles = False):
    H, W = chase_rgb.shape[:2]
    is_stereo = eye_rgb.ndim == 4
    frame = np.full((H, W + PANEL_W, 3), (18, 22, 30), dtype = np.uint8)
    frame[:, :W] = chase_rgb

    # high-res head cam pip (single eye or stereo L | R pair)

    hr_views = head_hr_rgb if is_stereo else (head_hr_rgb,)
    hr_labels = ('LEFT EYE', 'RIGHT EYE') if is_stereo else ('HEAD CAM',)
    pip_h, pip_w = hr_views[0].shape[:2]
    gap = 4 if is_stereo else 0
    total_w = pip_w * len(hr_views) + gap * (len(hr_views) - 1)
    frame[10:14 + pip_h, 10:14 + total_w] = (230, 235, 245)
    for i, (hr, label) in enumerate(zip(hr_views, hr_labels)):
        x0 = 12 + i * (pip_w + gap)
        if i > 0:
            frame[12:12 + pip_h, x0 - gap:x0] = (30, 36, 46)
        frame[12:12 + pip_h, x0:x0 + pip_w] = hr
        draw_text(frame, label, (x0 + 2, 16 + pip_h), (240, 245, 255))

    # bottom status banner

    frame[H - 26:H, :W] = (frame[H - 26:H, :W].astype(np.int32) * 35 // 100).astype(np.uint8)
    status = 'CRASH' if crashed else ('NO-OBS' if hide_obstacles else ('BLIND' if blind else ('STEREO' if is_stereo else 'VISION')))
    scol = (255, 90, 90) if crashed else ((255, 195, 70) if (blind or hide_obstacles) else (110, 245, 145))
    draw_text(frame, f'{title}   X:{duck_x:+.2f}m   CLR:{cleared}', (12, H - 19), (235, 240, 245))
    draw_text(frame, status, (W - 76, H - 19), scol)

    # exact 16x16 network input(s) (integer upscale with 1px pixel grid)

    border_col = (220, 140, 70) if blind else (90, 180, 220)
    px0 = W + (PANEL_W - EYE_TILE) // 2
    y_eye = 26

    if is_stereo:
        tile = 128
        gap = 8
        sx0 = W + (PANEL_W - (tile * 2 + gap)) // 2
        draw_text(frame, '16x16 STEREO (L | R)', (W + 76, 8), (130, 220, 255))
        for ei, label in enumerate(('L', 'R')):
            ex = sx0 + ei * (tile + gap)
            frame[y_eye - 2:y_eye + tile + 2, ex - 2:ex + tile + 2] = border_col
            frame[y_eye:y_eye + tile, ex:ex + tile] = upscale_pixel_grid(eye_rgb[ei], tile, blind = blind)
            draw_text(frame, label, (ex + tile // 2 - 3, y_eye + tile + 4), (175, 210, 235))

        # live |L - R| stereo parallax map
        diff_sz = 64
        dx0, dy0 = W + (PANEL_W - diff_sz) // 2, y_eye + tile + 32
        draw_text(frame, '|L-R| PARALLAX', (W + 96, dy0 - 14), (180, 200, 220))
        diff_rgb = np.zeros((VISION_H, VISION_W, 3), dtype = np.float32) if blind else np.clip(np.abs(eye_rgb[0] - eye_rgb[1]) * 2.5, 0.0, 1.0)
        frame[dy0 - 2:dy0 + diff_sz + 2, dx0 - 2:dx0 + diff_sz + 2] = (110, 130, 160)
        frame[dy0:dy0 + diff_sz, dx0:dx0 + diff_sz] = upscale_pixel_grid(diff_rgb, diff_sz)
    else:
        draw_text(frame, '16x16 DUCK VIEW', (px0 + 54, 8), (130, 220, 255))
        frame[y_eye - 2:y_eye + EYE_TILE + 2, px0 - 2:px0 + EYE_TILE + 2] = border_col
        frame[y_eye:y_eye + EYE_TILE, px0:px0 + EYE_TILE] = upscale_pixel_grid(eye_rgb, EYE_TILE, blind = blind)

    # steering indicator bar

    y_bar, mid_x = y_eye + EYE_TILE + 8, px0 + EYE_TILE // 2
    frame[y_bar:y_bar + 10, px0:px0 + EYE_TILE] = (40, 48, 60)
    frame[y_bar:y_bar + 10, mid_x - 1:mid_x + 2] = (180, 190, 205)
    bar = int(round(np.clip(steer_val, -1.0, 1.0) * (EYE_TILE // 2 - 4)))
    if bar > 0:
        frame[y_bar + 2:y_bar + 8, mid_x - bar:mid_x] = (90, 240, 140)
    elif bar < 0:
        frame[y_bar + 2:y_bar + 8, mid_x:mid_x - bar] = (255, 175, 70)

    # live top-down path map

    map_sz = 184
    mx0, my0 = W + (PANEL_W - map_sz) // 2, y_bar + 30
    draw_text(frame, 'TOP-DOWN PATH', (mx0 + 46, y_bar + 14), (180, 200, 220))
    idx = np.linspace(0, minimap_rgb.shape[0] - 1, map_sz).astype(np.int64)
    frame[my0 - 2:my0 + map_sz + 2, mx0 - 2:mx0 + map_sz + 2] = (70, 85, 105)
    frame[my0:my0 + map_sz, mx0:mx0 + map_sz] = minimap_rgb[np.ix_(idx, idx)]
    return frame

@torch.no_grad()
def rollout_and_render_episode(agent, *, obs_pos, obs_active, title = 'AVOID', horizon = 350, latent_id = 0, latent = None, blind = False, hide_obstacles_in_vision = False, stereo = True, stereo_baseline = STEREO_BASELINE, out_mp4 = None):
    env = MicroduckVisionAvoidEnv(num_envs = 1, horizon = horizon, seed = 0, blind = blind, hide_obstacles_in_vision = hide_obstacles_in_vision, stereo = stereo, stereo_baseline = stereo_baseline)
    env._apply_specs([0], [dict(mode = 'custom', target = 1.5, scale = 0.0)], custom_obstacles = [(obs_pos, obs_active)])

    m = env.model
    for i in range(NUM_OBSTACLES):
        m.geom_pos[env._obs_gids[i]] = obs_pos[i]
    d = mujoco.MjData(m)

    chase_rend = mujoco.Renderer(m, height = CHASE_SIZE[0], width = CHASE_SIZE[1])
    head_rend = mujoco.Renderer(m, height = PIP_SIZE, width = PIP_SIZE)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.10, 152, -22

    if latent is not None:
        latent = torch.as_tensor(latent, dtype = torch.float32, device = agent.device)
        latent = latent[None] if latent.ndim == 1 else latent

    frames, trail_xy, trace = [], [], []
    cleared, crashed = 0, False
    agent.eval()

    def render_head(cam_name):
        head_rend.update_scene(d, camera = cam_name)
        return head_rend.render().copy()

    def snap(q, steer_v, yaw_v):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [float(q[0]) + 0.30, float(q[1]) * 0.4, 0.14]
        chase_rend.update_scene(d, camera = cam)
        head_hr = tuple(render_head(c) for c in STEREO_CAMERAS) if stereo else render_head('head_camera')
        mm = render_topdown_minimap(196, trail_xy, float(q[0]), float(q[1]), yaw_v, obs_pos, obs_active, crashed)
        return compose_frame(
            chase_rend.render(), head_hr, env._last_rgb[0].copy(), mm,
            title = title, duck_x = float(q[0]), steer_val = steer_v,
            cleared = cleared, crashed = crashed, blind = blind, hide_obstacles = hide_obstacles_in_vision,
        )

    for step_i in range(horizon):
        q0 = np.asarray(env.eng.qpos)[0]
        dx, dy, yaw = float(q0[0]), float(q0[1]), float(quat_yaw(q0[3:7]))
        trail_xy.append((dx, dy))

        state = torch.from_numpy(np.ascontiguousarray(env._obs[[0]])).float().to(agent.device)
        act_np = agent.get_actor_actions(state, latent_id = latent_id, latent = latent, sample = False, use_unwrapped_model = True).cpu().numpy()
        steer_val = float(np.clip(rescale_from_to(act_np[0, -1], to_range = ACTION_INTERFACE_RANGE), -1.0, 1.0))

        frames.append(snap(q0, steer_val, yaw))
        trace.append(dict(step = step_i, x = round(dx, 4), y = round(dy, 4), yaw = round(yaw, 4), steer = round(steer_val, 3)))

        _, _, term, trunc, meta = env.step_inner(act_np, [0])
        cleared, crashed = int(meta['cleared'][0]), bool(meta['crashed'][0])

        if bool(term[0]) or bool(trunc[0]):
            frames.extend([snap(np.asarray(env.eng.qpos)[0], steer_val, yaw)] * 15)
            break

    chase_rend.close()
    head_rend.close()
    env.close()

    if out_mp4 is not None:
        out_path = Path(out_mp4)
        out_path.parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(out_path, frames, fps = CONTROL_HZ)
        print(f'[render] saved {out_path} ({len(frames)} frames, x={trace[-1]["x"]:+.2f}m, cleared={cleared}, crashed={crashed})')

    return frames, trace, dict(x = trace[-1]['x'], cleared = cleared, crashed = crashed, steps = len(trace))

def save_storyboard(out_png, scenario_results, vis_metrics, blind_metrics, stereo = True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize = (16, 11), facecolor = '#12161e')
    gs = fig.add_gridspec(3, 4, height_ratios = [1.0, 1.0, 1.1], hspace = 0.28, wspace = 0.12)

    top_keys = [k for k in ('slalom', 'double_rl', 'right', 'left') if k in scenario_results][:2]
    for row_i, key in enumerate(top_keys):
        frames = scenario_results[key]['frames']
        for col_i, fi in enumerate(np.linspace(0, max(0, len(frames) - 16), 4).astype(int)):
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.imshow(frames[fi])
            ax.set_title(f'{key.upper()} (t={fi / CONTROL_HZ:.1f}s)', color = '#e6edf3', fontsize = 10, pad = 4)
            ax.axis('off')

    ax_traj = fig.add_subplot(gs[2, :2], facecolor = '#181e28')
    ax_traj.axhline(CORRIDOR_HALF_W, color = '#1eb8e6', lw = 2, ls = '--', label = 'Corridor curb')
    ax_traj.axhline(-CORRIDOR_HALF_W, color = '#1eb8e6', lw = 2, ls = '--')
    colors = dict(left = '#4ade80', right = '#60a5fa', center = '#facc15', double_rl = '#fb923c', slalom = '#c084fc')
    for key, col in colors.items():
        if key not in scenario_results:
            continue
        res = scenario_results[key]
        ax_traj.plot([p['x'] for p in res['trace']], [p['y'] for p in res['trace']], color = col, lw = 2.4, label = f'Vision ({key})')
        if key == 'slalom':
            for oi in range(NUM_OBSTACLES):
                if res['obs_active'][oi]:
                    ox, oy = res['obs_pos'][oi, 0], res['obs_pos'][oi, 1]
                    ax_traj.add_patch(plt.Rectangle((ox - OBS_HALF_X, oy - OBS_HALF_Y), 2 * OBS_HALF_X, 2 * OBS_HALF_Y, facecolor = '#ef4444', edgecolor = '#fca5a5', alpha = 0.8))

    if 'slalom_blind' in scenario_results:
        btr = scenario_results['slalom_blind']['trace']
        ax_traj.plot([p['x'] for p in btr], [p['y'] for p in btr], color = '#f87171', lw = 2.2, ls = ':', label = 'Obs-Hidden Vision (slalom)')

    ax_traj.set(xlim = (-0.1, 2.0), ylim = (-0.6, 0.6), xlabel = 'Forward X (m)', ylabel = 'Lateral Y (m)')
    ax_traj.xaxis.label.set_color('#cbd5e1')
    ax_traj.yaxis.label.set_color('#cbd5e1')
    ax_traj.set_title('Microduck Trajectories (Slalom Obstacles Shown)', color = '#f1f5f9', fontsize = 11)
    ax_traj.tick_params(colors = '#94a3b8')
    ax_traj.legend(facecolor = '#1e2633', edgecolor = '#334155', labelcolor = '#e2e8f0', fontsize = 8, loc = 'upper right')

    ax_bar = fig.add_subplot(gs[2, 2:], facecolor = '#181e28')
    names = ['Pass Rate\n(>=1 obs)', 'Obs Crash\nRate', 'Mean Obs\nCleared', 'Forward X\n(m)', 'Steer Sep\n(m, L vs R)']
    keys = ('pass_rate', 'obs_crash', 'cleared', 'x', 'steer_sep')
    v_vals = [vis_metrics[k] for k in keys]
    b_vals = [blind_metrics[k] for k in keys]
    idx, w = np.arange(len(names)), 0.36
    ax_bar.bar(idx - w / 2, v_vals, w, color = '#4ade80', label = 'Stereo 2x16x16 Vision' if stereo else '16x16 Vision')
    ax_bar.bar(idx + w / 2, b_vals, w, color = '#f87171', label = 'Obs-Hidden Vision')
    ymax, ymin = max(1.05, max(v_vals + b_vals) * 1.22), min(0.0, min(v_vals + b_vals) - 0.12)
    ax_bar.set_ylim(ymin, ymax)
    pad = 0.025 * (ymax - ymin)
    for i, (vv, bv) in enumerate(zip(v_vals, b_vals)):
        ax_bar.text(i - w / 2, vv + (pad if vv >= 0 else -pad * 2.2), f'{vv:.2f}', ha = 'center', va = 'bottom', color = '#dcfce7', fontsize = 8)
        ax_bar.text(i + w / 2, bv + (pad if bv >= 0 else -pad * 2.2), f'{bv:.2f}', ha = 'center', va = 'bottom', color = '#fee2e2', fontsize = 8)
    ax_bar.set_xticks(idx)
    ax_bar.set_xticklabels(names, color = '#cbd5e1', fontsize = 9)
    ax_bar.tick_params(colors = '#94a3b8')
    ax_bar.set_title('Paired Ablation: Vision vs Obstacles-Hidden (128 Trials)', color = '#f1f5f9', fontsize = 11)
    ax_bar.legend(facecolor = '#1e2633', edgecolor = '#334155', labelcolor = '#e2e8f0', fontsize = 9)

    out_png.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out_png, dpi = 140, bbox_inches = 'tight', facecolor = fig.get_facecolor())
    plt.close(fig)
    print(f'[render] saved storyboard {out_png}')

# cli commands: train / render / evaluate_ablation

def render(
    checkpoint = 'experiments/microduck_vision_avoid/ckpt.pt',
    out_dir = 'experiments/microduck_vision_avoid/videos',
    horizon = 600,
    latent_id = 0,
    device = 'auto',
):
    agent, pkg = load_vision_agent(checkpoint, device = device)
    stereo = is_stereo_shape(pkg.get('vision_shape'))
    stereo_baseline = float(pkg.get('stereo_baseline', STEREO_BASELINE))
    latent = torch.zeros(agent.dim_latent) if agent.has_fixed_latents else None
    if not agent.has_fixed_latents and 'best_latent' in pkg and latent_id == 0:
        latent_id = int(pkg['best_latent'])

    out = Path(out_dir)
    out.mkdir(parents = True, exist_ok = True)

    def layout(pts):
        pos = np.tile(PARKED_OBS_POS[None], (NUM_OBSTACLES, 1)).astype(np.float32)
        act = np.zeros(NUM_OBSTACLES, bool)
        for i, (ox, oy) in enumerate(pts):
            pos[i], act[i] = [ox, oy, OBS_HALF_Z], True
        return pos, act

    courses = dict(
        left = layout([(0.48, +0.10)]),
        right = layout([(0.48, -0.10)]),
        center = layout([(0.54, 0.00)]),
        double_rl = layout([(0.48, -0.10), (1.02, +0.14)]),
        slalom = layout([(0.46, +0.10), (0.98, -0.06), (1.46, +0.14)]),
    )

    stereo_kw = dict(stereo = stereo, stereo_baseline = stereo_baseline)
    results = {}
    for name, (op, oa) in courses.items():
        frames, trace, summary = rollout_and_render_episode(
            agent, obs_pos = op, obs_active = oa, title = name.upper(),
            horizon = horizon, latent_id = latent_id, latent = latent, out_mp4 = out / f'avoid_{name}.mp4', **stereo_kw,
        )
        results[name] = dict(frames = frames, trace = trace, summary = summary, obs_pos = op, obs_active = oa)

    slalom_op, slalom_oa = courses['slalom']
    bf, btr, bs = rollout_and_render_episode(
        agent, obs_pos = slalom_op, obs_active = slalom_oa, title = 'OBS HIDDEN',
        horizon = horizon, latent_id = latent_id, latent = latent,
        hide_obstacles_in_vision = True, out_mp4 = out / 'avoid_slalom_no_obs_vision.mp4', **stereo_kw,
    )
    results['slalom_blind'] = dict(frames = bf, trace = btr, summary = bs, obs_pos = slalom_op, obs_active = slalom_oa)

    vf = results['slalom']['frames']
    sep = np.full((vf[0].shape[0], 16, 3), (220, 225, 235), dtype = np.uint8)
    comb = [np.concatenate([vf[min(i, len(vf) - 1)], sep, bf[min(i, len(bf) - 1)]], axis = 1) for i in range(max(len(vf), len(bf)))]
    imageio.mimsave(out / 'vision_vs_no_obs_slalom.mp4', comb, fps = CONTROL_HZ)

    eval_h = min(horizon, 460)
    eval_env = MicroduckVisionAvoidEnv(num_envs = 128, horizon = eval_h, seed = 2026, **stereo_kw)
    vis_m = evaluate_avoidance(eval_env, agent, n_per_group = 32, horizon = eval_h, latent_id = latent_id, latent = latent)
    no_obs_m = evaluate_avoidance(eval_env, agent, n_per_group = 32, horizon = eval_h, latent_id = latent_id, latent = latent, hide_obstacles_in_vision = True)
    bld_m = evaluate_avoidance(eval_env, agent, n_per_group = 32, horizon = eval_h, latent_id = latent_id, latent = latent, blind = True)
    eval_env.close()

    save_storyboard(out / 'storyboard.png', results, vis_m, no_obs_m, stereo = stereo)
    summary = dict(stereo = stereo, vision = vis_m, no_obs_vision = no_obs_m, blinded = bld_m, videos = {k: v['summary'] for k, v in results.items()})
    (out / 'ablation.json').write_text(json.dumps(summary, indent = 2))
    return summary

def evaluate_ablation(
    checkpoint = 'experiments/microduck_vision_avoid/ckpt.pt',
    n_per_group = 32,
    horizon = 350,
    latent_id = 0,
    device = 'auto',
    seed = 2026,
):
    agent, pkg = load_vision_agent(checkpoint, device = device)
    use_vision = pkg.get('vision_shape') is not None
    stereo = is_stereo_shape(pkg.get('vision_shape'))
    stereo_baseline = float(pkg.get('stereo_baseline', STEREO_BASELINE))
    latent = torch.zeros(agent.dim_latent) if agent.has_fixed_latents else None
    if 'best_latent' in pkg and latent_id == 0:
        latent_id = int(pkg['best_latent'])

    env = MicroduckVisionAvoidEnv(num_envs = 4 * n_per_group, horizon = horizon, seed = seed, use_vision = use_vision, stereo = stereo, stereo_baseline = stereo_baseline)
    vis = evaluate_avoidance(env, agent, n_per_group = n_per_group, horizon = horizon, latent_id = latent_id, latent = latent, seed = seed)
    no_obs = evaluate_avoidance(env, agent, n_per_group = n_per_group, horizon = horizon, latent_id = latent_id, latent = latent, hide_obstacles_in_vision = True, seed = seed)
    bld = evaluate_avoidance(env, agent, n_per_group = n_per_group, horizon = horizon, latent_id = latent_id, latent = latent, blind = True, seed = seed)
    env.close()

    res = dict(stereo = stereo, vision = vis, no_obs_vision = no_obs, blinded = bld)
    print(json.dumps(res, indent = 2))
    return res

def train(
    save_path = 'experiments/microduck_vision_avoid/ckpt.pt',
    log_path = 'experiments/microduck_vision_avoid/metrics.jsonl',
    total_env_steps = 3_000_000,
    num_envs = 512,
    num_latents = 16,
    episodes_per_latent = 32,
    latent_mode = 'gene_pool',
    dim_latent = 16,
    horizon = 350,
    epochs = 4,
    batch_size = 2048,
    learning_rate = 5e-4,
    weight_decay = 1e-4,
    entropy_weight = 0.0025,
    actor_dim = 128,
    actor_mlp_depth = 2,
    critic_dim = 128,
    critic_mlp_depth = 2,
    use_hpo = True,
    per_action_dim = True,
    max_grad_norm = 0.5,
    eval_every = 4,
    eval_per_group = 16,
    device = 'auto',
    resume_from = '',
    init_from_proprio = '',
    use_vision = True,
    stereo = True,
    stereo_baseline = STEREO_BASELINE,
    stereo_share_params = True,
    stereo_combine = 'concat',
    stereo_view_embed = 'add',
    coord_conv = False,
    vision_fusion = 'concat',
    pool_weight = None,
    obstacles_only = False,
    curriculum = 'auto',
    do_render = True,
    seed = 42,
):
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '4')))
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = resolve_device(device)
    save_p, log_p = Path(save_path).resolve(), Path(log_path).resolve()
    save_p.parent.mkdir(parents = True, exist_ok = True)
    log_p.parent.mkdir(parents = True, exist_ok = True)
    log_p.write_text('')

    sgs_kwargs = dict(
        target = 0.66, kappa = 5.0, eps = 1e-5, window = 100, temperature = 2.0,
        uniform_prob = 0.25, log_every = 128, log_path = str(log_p.with_suffix('.sgs.csv')), seed = seed,
    )
    env = MicroduckVisionAvoidEnv(
        num_envs = num_envs, horizon = horizon, seed = seed, sgs_kwargs = sgs_kwargs,
        use_vision = use_vision, stereo = stereo, stereo_baseline = stereo_baseline,
        obstacles_only = obstacles_only, curriculum = curriculum,
    )

    vision_kwargs = make_vision_kwargs(
        coord_conv = coord_conv, vision_fusion = vision_fusion, pool_weight = pool_weight,
        stereo = env.stereo, stereo_share_params = stereo_share_params,
        stereo_combine = stereo_combine, stereo_view_embed = stereo_view_embed,
    ) if use_vision else dict()
    agent = build_vision_agent(
        env.obs_dim, env.action_dim,
        num_latents = num_latents, dim_latent = dim_latent, latent_mode = latent_mode,
        actor_dim = actor_dim, actor_mlp_depth = actor_mlp_depth,
        critic_dim = critic_dim, critic_mlp_depth = critic_mlp_depth,
        vision_shape = env.vision_shape, vision_kwargs = vision_kwargs,
        agent_kwargs = dict(
            actor_lr = learning_rate, critic_lr = learning_rate,
            actor_weight_decay = weight_decay, critic_weight_decay = weight_decay,
            batch_size = batch_size, max_grad_norm = max_grad_norm,
            actor_loss_kwargs = dict(
                entropy_weight = entropy_weight, eps_clip = 0.2, norm_advantages = True,
                use_hpo = use_hpo, per_action_dim = per_action_dim,
            ),
        ),
    ).to(dev)

    init_msg = init_agent(agent, resume_from, init_from_proprio)
    epo = EPO(agent, episodes_per_latent = episodes_per_latent, max_episode_length = horizon, action_sample_temperature = 1.0)

    if use_vision:
        eye_desc = f'2x{VISION_H}x{VISION_W}x{VISION_C} Stereo ({stereo_combine}/{"shared" if stereo_share_params else "sep"}/{stereo_view_embed}, B={stereo_baseline:.2f}m)' if env.stereo else f'{VISION_H}x{VISION_W}x{VISION_C} RGB'
        vis_desc = f'{eye_desc} (VisionSimba{"+coord" if coord_conv else ""}/{vision_fusion})'
    else:
        vis_desc = 'NO VISION'
    print(f'[Vision-Avoid] {num_envs} ducks | obs={env.obs_dim} ({env.proprio_dim} proprio + {vis_desc}) | act={env.action_dim} | device={dev} | {init_msg}', flush = True)

    pbar = tqdm(total = total_env_steps, desc = 'Microduck Stereo Vision Avoid' if env.stereo else 'Microduck 16x16 Vision Avoid', unit = 'step', unit_scale = True, dynamic_ncols = True)
    total_steps = cycle = best_latent = 0
    best_score = -float('inf')
    t_start = time.time()

    try:
        while total_steps < total_env_steps:
            cycle += 1
            t0 = time.perf_counter()
            rollout = epo.gather_experience_from(env)
            t_gather = time.perf_counter() - t0

            steps_this = len(rollout.memories)
            total_steps += steps_this

            t0 = time.perf_counter()
            _, fitness = agent.learn_from(rollout, epochs = epochs)
            t_learn = time.perf_counter() - t0

            mean_ret = float(rollout.cumulative_rewards.mean().item())
            if fitness is not None and agent.has_latent_genes:
                best_latent = int(fitness.argmax().item())

            frontier = int(np.nan_to_num(env.sgs.probs.cpu().numpy(), nan = -1).argmax())
            f_mode = env.bank_specs[frontier][0]

            record = dict(
                cycle = cycle, total_steps = total_steps, mean_reward = round(mean_ret, 2),
                best_latent = best_latent, wall_time = round(time.time() - t_start, 1),
                gather_time = round(t_gather, 2), learn_time = round(t_learn, 2),
                sgs_frontier = frontier, sgs_frontier_mode = f_mode,
                sgs_rates = np.round(np.nan_to_num(env.sgs.success_rates.cpu().numpy(), nan = -1.0), 3).tolist(),
                **env.ep_stats,
            )

            if cycle % eval_every == 0 or total_steps >= total_env_steps:
                lat_vec = torch.zeros(dim_latent) if agent.has_fixed_latents else None
                vis_m = evaluate_avoidance(env, agent, n_per_group = eval_per_group, horizon = horizon, latent_id = best_latent, latent = lat_vec)
                bld_m = evaluate_avoidance(env, agent, n_per_group = eval_per_group, horizon = horizon, latent_id = best_latent, latent = lat_vec, hide_obstacles_in_vision = True) if use_vision else vis_m
                env.sgs.reset()

                record['eval_vision'], record['eval_blind'] = vis_m, bld_m

                score = (
                    vis_m['cleared'] + 0.6 * vis_m['pass_rate'] + 0.4 * min(vis_m['left_pass'], vis_m['right_pass'])
                    + 0.4 * max(0.0, vis_m['steer_sep']) - 0.8 * vis_m['obs_crash']
                    - 0.7 * vis_m['wall_crash'] - 0.5 * vis_m['fall_rate'] + 0.25 * vis_m['x']
                )
                meta_kw = dict(obs_dim = env.obs_dim, vision_shape = env.vision_shape, vision_kwargs = vision_kwargs, best_latent = best_latent, stereo_baseline = env.stereo_baseline)
                if score > best_score:
                    best_score = score
                    save_checkpoint(agent, save_p, **meta_kw)
                save_checkpoint(agent, save_p.with_name('ckpt_last.pt'), **meta_kw)

                tqdm.write(
                    f'[c{cycle:03d} | {total_steps / 1e6:.2f}M | {record["wall_time"]:.0f}s] ret={mean_ret:+.1f} '
                    f'sgs={f_mode} | VIS: clr={vis_m["cleared"]:.2f} pass={vis_m["pass_rate"]:.2f} '
                    f'(L={vis_m["left_pass"]:.2f} C={vis_m["center_pass"]:.2f} R={vis_m["right_pass"]:.2f} SL={vis_m["slalom_cleared"]:.2f}) '
                    f'crash={vis_m["obs_crash"]:.2f} x={vis_m["x"]:+.2f}m sep={vis_m["steer_sep"]:+.2f}m '
                    f'| NOOBS: clr={bld_m["cleared"]:.2f} crash={bld_m["obs_crash"]:.2f}'
                )

            with log_p.open('a') as f:
                f.write(json.dumps(record) + '\n')

            pbar.update(min(steps_this, max(0, total_env_steps - pbar.n)))
            pbar.set_postfix(c = cycle, ret = f'{mean_ret:+.1f}', g = f'{t_gather:.1f}s', l = f'{t_learn:.1f}s', f = f_mode)
    finally:
        save_checkpoint(agent, save_p.with_name('ckpt_last.pt'), obs_dim = env.obs_dim, vision_shape = env.vision_shape, vision_kwargs = vision_kwargs, best_latent = best_latent, stereo_baseline = env.stereo_baseline)
        pbar.close()
        env.close()
        print(f'\n[Vision-Avoid] finished {total_steps:,} steps in {time.time() - t_start:.0f}s -> {save_p}')

    if do_render and save_p.exists():
        render(checkpoint = str(save_p), out_dir = str(save_p.with_name('videos')), horizon = horizon, latent_id = best_latent, device = device)

if __name__ == '__main__':
    fire.Fire(dict(train = train, render = render, evaluate_ablation = evaluate_ablation))
