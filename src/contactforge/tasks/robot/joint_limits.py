import json
import math

import mujoco

from contactforge.utils.paths import ROOT


def position_limits(hand):
    specification = json.loads((ROOT / "configs/hands" / (hand + ".json")).read_text())
    return {
        name: {"lower_deg": limits["lower_deg"]}
        for name, limits in specification["limits"]["joints"].items()
        if "lower_deg" in limits
    }


def apply_position_limits(root, hand):
    limits = position_limits(hand)
    if limits and root.find("compiler").get("angle") != "radian":
        raise ValueError("Configured position limits require a radian model")
    for name, settings in limits.items():
        joint = root.find(f'.//worldbody//joint[@name="{name}"]')
        motors = [motor for motor in root.find("actuator") if motor.get("joint") == name]
        if joint is None or len(motors) != 1:
            raise ValueError(f"{name}: expected one joint and one direct actuator")
        motor = motors[0]
        lower = math.radians(settings["lower_deg"])
        _, upper = joint.get("range").split()
        _, target_upper = motor.get("ctrlrange").split()
        gear = list(map(float, motor.get("gear", "1").split()))
        if gear[0] != 1 or any(gear[1:]):
            raise ValueError(f"{name}: configured position bounds require unit gear")
        if not math.isfinite(lower) or lower >= min(float(upper), float(target_upper)):
            raise ValueError(f"{name}: invalid configured position lower bound")
        joint.set("range", f"{lower:.17g} {upper}")
        joint.set("limited", "true")
        motor.set("ctrlrange", f"{lower:.17g} {target_upper}")
        motor.set("ctrllimited", "true")


def apply_model_position_limits(model, hand, control=None):
    for name, settings in position_limits(hand).items():
        joint = model.joint(name).id
        motors = [
            aid
            for aid in range(model.nu)
            if model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[aid, 0] == joint
        ]
        if len(motors) != 1:
            raise ValueError(f"{name}: expected one direct joint actuator")
        motor = motors[0]
        lower = math.radians(settings["lower_deg"])
        gear = model.actuator_gear[motor]
        if gear[0] != 1 or any(gear[1:]):
            raise ValueError(f"{name}: configured position bounds require unit gear")
        if not math.isfinite(lower) or lower >= min(
            model.jnt_range[joint, 1], model.actuator_ctrlrange[motor, 1]
        ):
            raise ValueError(f"{name}: invalid configured position lower bound")
        model.jnt_range[joint, 0] = lower
        model.jnt_limited[joint] = True
        model.actuator_ctrlrange[motor, 0] = lower
        model.actuator_ctrllimited[motor] = True
        if control is not None:
            control["target_lower"][motor] = lower
    return model
