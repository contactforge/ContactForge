from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np

from contactforge.utils.paths import ROOT, project_path


@dataclass
class HandConfig:
    values: dict
    directory: Path

    @classmethod
    def load(cls, path):
        path = Path(path)
        values = json.loads(path.read_text())
        shared_path = ROOT / 'configs/hands' / (values['name'] + '.json')
        if path.resolve() != shared_path.resolve():
            shared = json.loads(shared_path.read_text())
            for key in ('canonical_data', 'import'):
                if key in values:
                    shared[key] = values[key]
            values = shared
        for key in ("robot_xml", "canonical_data"):
            values[key] = str(project_path(values[key]))
        if values.get("import"):
            values["import"] = {
                key: value if isinstance(value, dict) else str(project_path(value))
                for key, value in values["import"].items()
            }
        return cls(values, path.parent)

    @classmethod
    def from_data(cls, data_dir):
        path = Path(data_dir) / "hand.json"
        return cls.load(path)

    def ik_adapter(self):
        adapter = deepcopy(self.values['ik'])
        for key in ('name', 'wrist_joints', 'object_joint'):
            adapter[key] = deepcopy(self.values[key])
        for name, finger in adapter['fingers'].items():
            finger['joints'] = list(self.values['fingers'][name]['joints'])
            finger['points'].append(
                dict(kind='site', name=self.values['fingers'][name]['tip_site'])
            )
        return adapter

    def apply_wrist_limits(self, model):
        for actuator in range(model.nu):
            if model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            joint = model.joint(int(model.actuator_trnid[actuator, 0])).name
            if joint in self.values['wrist_joints']:
                index = self.values['wrist_joints'].index(joint)
                limit = self.values['control'][
                    'wrist_force_limit' if index < 3 else 'wrist_torque_limit'
                ]
                model.actuator_forcelimited[actuator] = True
                model.actuator_forcerange[actuator] = [-limit, limit]
        return model

    def apply_wrist_xml_limits(self, root):
        for motor in root.find('actuator'):
            joint = motor.get('joint')
            if joint in self.values['wrist_joints']:
                index = self.values['wrist_joints'].index(joint)
                limit = self.values['control'][
                    'wrist_force_limit' if index < 3 else 'wrist_torque_limit'
                ]
                motor.set('forcelimited', 'true')
                motor.set('forcerange', f'{-limit} {limit}')

    @property
    def finger_names(self):
        return tuple(self.values["fingers"])

    def validate(self, model):
        n = hand_joint_count(model)
        obj = model.joint(self.values["object_joint"]).id
        assert model.jnt_type[obj] == mujoco.mjtJoint.mjJNT_FREE
        assert model.jnt_qposadr[obj] == n and model.jnt_dofadr[obj] == n
        k = model.njnt - n
        assert np.all(model.jnt_type[n:] == mujoco.mjtJoint.mjJNT_FREE)
        assert model.nv == n + 6 * k and model.nq == n + 7 * k
        assert np.all(np.isin(model.jnt_type[:n], [2, 3]))
        assert np.array_equal(model.jnt_qposadr[:n], np.arange(n))
        assert np.array_equal(model.jnt_dofadr[:n], np.arange(n))
        assert model.body(self.values["object_body"]).id == model.nbody - k
        wrist = [model.joint(j).id for j in self.values["wrist_joints"]]
        assert wrist == list(range(6))
        groups = [[model.joint(j).id for j in f["joints"]] for f in self.values["fingers"].values()]
        assert sorted(j for group in groups for j in group) == list(range(6, n))
        return n, groups

    def geometry_points(self, model):
        bodies, offsets = [], []
        for finger in self.values["fingers"].values():
            assert len(finger["points"]) == 3
            for point in finger["points"]:
                if "site" in point:
                    site = model.site(point["site"]).id
                    bodies.append(int(model.site_bodyid[site]))
                    offsets.append(model.site_pos[site].copy())
                else:
                    bodies.append(model.body(point["body"]).id)
                    offsets.append(point.get("offset", [0, 0, 0]))
        return np.array(bodies).reshape(-1, 3), np.array(offsets).reshape(-1, 3, 3)


def position_control_map(model):
    mapping = np.zeros((model.nu, hand_joint_count(model)))
    for aid in range(model.nu):
        target = model.actuator_trnid[aid, 0]
        transmission = model.actuator_trntype[aid]
        if transmission == mujoco.mjtTrn.mjTRN_JOINT:
            terms = [(target, 1.0)]
        elif transmission == mujoco.mjtTrn.mjTRN_TENDON:
            terms = []
            start = model.tendon_adr[target]
            for wrap in range(start, start + model.tendon_num[target]):
                assert model.wrap_type[wrap] == mujoco.mjtWrap.mjWRAP_JOINT
                terms.append((model.wrap_objid[wrap], model.wrap_prm[wrap]))
        else:
            raise ValueError(f"Unsupported position transmission: {transmission}")
        for joint, coefficient in terms:
            mapping[aid, model.jnt_qposadr[joint]] += model.actuator_gear[aid, 0] * coefficient
    return mapping


def hand_joint_count(model):
    return int(np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
