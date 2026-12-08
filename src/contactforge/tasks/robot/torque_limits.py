import mujoco
import numpy as np


def apply_torque_limits(model, hand, scale):
    if not 0 < scale <= 1:
        raise ValueError("hand_torque_scale must be in (0, 1]")
    spec = hand.values["limits"]
    entries = []

    for actuator in range(model.nu):
        transmission = model.actuator_trntype[actuator]
        joint = int(model.actuator_trnid[actuator, 0])
        direct = transmission in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT)
        if direct and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE:
            continue
        if not direct and transmission != mujoco.mjtTrn.mjTRN_TENDON:
            raise ValueError(f"Unsupported torque transmission: {model.actuator(actuator).name}")
        source = "canonical model actuator_forcerange"
        effort = spec['joints'].get(model.joint(joint).name, {}).get('effort') if direct else None
        if effort is not None:
            gear = abs(float(model.actuator_gear[actuator, 0]))
            if not np.isfinite(effort) or effort <= 0 or gear == 0:
                raise ValueError('Invalid configured motor effort')
            original = np.array([-effort / gear, effort / gear])
            source = 'configs/hands/' + hand.values['name'] + '.json:limits'
        elif model.actuator_forcelimited[actuator]:
            original = model.actuator_forcerange[actuator].copy()
        elif scale == 1:
            continue
        else:
            raise ValueError(
                f'{model.actuator(actuator).name}: no configured or model torque limit'
            )
        if not np.isfinite(original).all() or original[0] >= original[1]:
            raise ValueError("Invalid original actuator torque range")
        model.actuator_forcelimited[actuator] = True
        model.actuator_forcerange[actuator] = original * scale
        entries.append(
            dict(
                name=model.actuator(actuator).name,
                source=source,
                original=original.tolist(),
                scale=scale,
                effective=model.actuator_forcerange[actuator].tolist(),
            )
        )
    joint_entries = []
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE and model.jnt_actfrclimited[joint]:
            effort = spec['joints'].get(model.joint(joint).name, {}).get('effort')
            original = (
                np.array([-effort, effort])
                if effort is not None
                else model.jnt_actfrcrange[joint].copy()
            )
            model.jnt_actfrcrange[joint] = original * scale
            joint_entries.append(
                dict(
                    name=model.joint(joint).name,
                    original=original.tolist(),
                    effective=model.jnt_actfrcrange[joint].tolist(),
                )
            )
    return dict(
        scale=scale,
        enforcement="physical actuator force limits; existing joint force limits",
        scope="finger motors, fixed tendons, and wrist rotation; translation force unchanged",
        actuators=entries,
        joints=joint_entries,
    )
