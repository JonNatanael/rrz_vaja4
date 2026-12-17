from math import radians
from pathlib import Path

from ikpy.chain import Chain

from utils.arms import Arm


URDF_PATH = Path(__file__).with_name("so101_rrz.urdf")
# URDF_PATH = Path(__file__).with_name("so101_new_calib.urdf")


# ['base_link', 'shoulder_link', 'upper_arm_link', 'lower_arm_link', 'wrist_link', '', '', 'moving_jaw_so101_v1_link']. Joints: ['gripper_frame_joint', '', 'wrist_roll', 'wrist_flex', 'elbow_flex', 'shoulder_lift', 'shoulder_pan']

def main():
    # chain = Chain.from_urdf_file(str(URDF_PATH), tip="gripper_frame_link") # 0.13
    # chain = Chain.from_urdf_file(str(URDF_PATH), tip="gripper") # 0.17
    # chain = Chain.from_urdf_file(str(URDF_PATH), tip="gripper_frame_joint") # 0.13
    # chain = Chain.from_urdf_file(str(URDF_PATH), tip="gripper_link") # 0.16
    chain = Chain.from_urdf_file(str(URDF_PATH), tip="gripper_frame_joint") # 0.13

    observation_keys = [
        f"{link.name}.pos" if link.joint_type == "revolute" else None
        for link in chain.links
    ]

    robot = Arm.pick().follower()
    robot.connect()
    try:
        robot.bus.disable_torque()

        while True:
            current_obs = robot.get_observation()
            joint_angles = [
                radians(current_obs[key]) if key is not None else 0.0
                for key in observation_keys
            ]
            x, y, z = chain.forward_kinematics(joint_angles)[:3, 3]
            print(
                f"\rGripper position (m, relative to base): x={x: .4f}, y={y: .4f}, z={z: .4f}",
                end="",
                flush=True,
            )
    except KeyboardInterrupt:
        pass
    finally:
        print()
        robot.disconnect()


if __name__ == "__main__":
    main()
