from pathlib import Path
import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.entity import Entity, EntityCfg, EntityArticulationInfoCfg
from mjlab.utils.spec_config import ActuatorCfg

UR5E_ROBOTIQ_XML: Path = (
    MJLAB_SRC_PATH / "asset_zoo" / "robots" / "ur5e_robotiq" / "xmls" / "ur5e_robotiq.xml"
)
assert UR5E_ROBOTIQ_XML.exists(), f"XML not found: {UR5E_ROBOTIQ_XML}"


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(UR5E_ROBOTIQ_XML))


# Use XML-defined actuators (no need to redefine them)
UR5E_ROBOTIQ_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(),  # Empty tuple - use XML actuators
)

UR5E_ROBOTIQ_ROBOT_CFG = EntityCfg(
    spec_fn=get_spec,
    articulation=UR5E_ROBOTIQ_ARTICULATION,
    init_state=EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "shoulder_pan_joint": -1.5708,
            "shoulder_lift_joint": -1.5708,
            "elbow_joint": 1.5708,
            "wrist_1_joint": -1.5708,
            "wrist_2_joint": -1.5708,
            "wrist_3_joint": 0.0,
            "left_driver_joint": 0.0,
            "left_spring_link_joint": 2.62,
            "left_follower": 2.62,
            "right_driver_joint": 0.0,
            "right_spring_link_joint": 2.62,
            "right_follower_joint": 2.62,
        },
    ),
)


if __name__ == "__main__":
    import mujoco.viewer as viewer
    robot = Entity(UR5E_ROBOTIQ_ROBOT_CFG)
    viewer.launch(robot.spec.compile())
