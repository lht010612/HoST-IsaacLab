"""Isaac Lab 2.3 task and local URDF configuration. Import after AppLauncher."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.converters import UrdfConverterCfg
from isaaclab.utils import configclass

from .config import ROOT, URDF, load_config, robot_description, xyzw_to_wxyz
from .assets import spawn_host_urdf


@configclass
class HoSTEnvCfg(DirectRLEnvCfg):
    decimation = 4
    episode_length_s = 10.0
    action_space = 23
    observation_space = 456
    state_space = 0
    sim = sim_utils.SimulationCfg(dt=0.005, render_interval=4)
    scene = InteractiveSceneCfg(num_envs=64, env_spacing=3.0, replicate_physics=True, clone_in_fabric=False)
    robot_cfg: ArticulationCfg | None = None
    task_name: str = "g1_ground"
    randomize: bool = True


def make_env_cfg(task_name, num_envs=64, device="cuda:0", randomize=True, seed=1):
    legacy, _ = load_config(task_name)
    cfg = HoSTEnvCfg()
    cfg.task_name = task_name
    cfg.randomize = randomize
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.scene.env_spacing = legacy.env.env_spacing
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.eye = (3.0, 3.0, 2.0)
    cfg.viewer.lookat = (0.0, 0.0, 0.2)
    cfg.decimation = legacy.control.decimation
    cfg.episode_length_s = legacy.env.episode_length_s
    cfg.sim.dt = legacy.sim.dt
    cfg.sim.device = device
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.gravity = tuple(legacy.sim.gravity)
    cfg.sim.physx.solver_type = legacy.sim.physx.solver_type
    cfg.sim.physx.bounce_threshold_velocity = legacy.sim.physx.bounce_threshold_velocity
    cfg.sim.physx.gpu_max_rigid_contact_count = legacy.sim.physx.max_gpu_contact_pairs
    cfg.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
        static_friction=legacy.terrain.static_friction, dynamic_friction=legacy.terrain.dynamic_friction,
        restitution=legacy.terrain.restitution,
    )
    names, _, limits = robot_description()
    effort = {name: limit[3] for name, limit in zip(names, limits)}
    velocity = {name: limit[2] for name, limit in zip(names, limits)}
    defaults = {name: legacy.init_state.default_joint_angles[name] for name in names}
    cfg.robot_cfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UrdfFileCfg(
            func=spawn_host_urdf,
            asset_path=str(URDF), usd_dir=str(ROOT / "outputs/isaaclab/assets/g1"), usd_file_name="g1_host.usd",
            fix_base=False, merge_fixed_joints=False, make_instanceable=False,
            self_collision=legacy.asset.self_collisions == 0,
            replace_cylinders_with_capsules=legacy.asset.replace_cylinder_with_capsule,
            activate_contact_sensors=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                target_type="none", gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, retain_accelerations=False,
                linear_damping=legacy.asset.linear_damping, angular_damping=legacy.asset.angular_damping,
                max_linear_velocity=legacy.asset.max_linear_velocity, max_angular_velocity=legacy.asset.max_angular_velocity,
                max_depenetration_velocity=legacy.sim.physx.max_depenetration_velocity,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=legacy.asset.self_collisions == 0,
                solver_position_iteration_count=legacy.sim.physx.num_position_iterations,
                solver_velocity_iteration_count=legacy.sim.physx.num_velocity_iterations,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=legacy.sim.physx.contact_offset, rest_offset=legacy.sim.physx.rest_offset,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(legacy.init_state.pos), rot=xyzw_to_wxyz(legacy.init_state.rot),
            joint_pos=defaults, joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=legacy.rewards.soft_dof_pos_limit,
        actuators={"effort": ImplicitActuatorCfg(
            joint_names_expr=[".*"], stiffness=0.0, damping=0.0, armature=legacy.asset.armature,
            effort_limit_sim=effort, velocity_limit_sim=velocity,
        )},
    )
    return cfg
