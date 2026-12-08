import json
import mujoco
import numpy as np


def validate(canonical, hand_name):
    from contactforge.tasks.robot.hand import HandConfig
    from contactforge.preprocessing.prepared_reference import velocities
    from contactforge.tasks.symmetry import AxialSymmetry
    from contactforge.preprocessing.ik_contract import validate_ik_package

    palm_audit = validate_ik_package(canonical, hand_name)
    AxialSymmetry(canonical / 'symmetries.json')
    hand = HandConfig.from_data(canonical)
    assert hand.values['name'] == hand_name
    model = mujoco.MjModel.from_xml_path(str(canonical / 'scene.xml'))
    n, groups = hand.validate(model)
    with np.load(canonical / 'reference.npz') as r:
        qpos, qvel, frames = r['qpos'], r['qvel'], r['frame_indices']
        assert qpos.shape[1] == model.nq and qvel.shape == (len(qpos), model.nv)
        hz = float(r['frequency'])
        assert hz in (30, 60, 120, 200, 400)
        assert np.isfinite(qpos).all() and np.isfinite(qvel).all()
        np.testing.assert_allclose(np.diff(r['time']), 1 / hz, atol=1e-10)
        from capture.frequency import validate_source_frames

        audit_path = canonical / 'ik_frequency.json'
        sampling_audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
        validate_source_frames(frames, sampling_audit)
        expected = velocities(model, qpos, hz)
        if palm_audit['method'] == 'pen_relative_fixed_tip':
            expected[:-1, :n] = np.diff(qpos[:, :n], axis=0) * hz
            expected[-1, :n] = expected[-2, :n]
        np.testing.assert_allclose(qvel, expected, atol=1e-10)
    layout = canonical / 'objects.json'
    packages = (
        [canonical / o['path'] for o in json.loads(layout.read_text())['objects']]
        if layout.exists()
        else [canonical]
    )
    for package in packages:
        with np.load(package / 'contact_labels20.npz') as labels:
            np.testing.assert_array_equal(labels['frame_indices'], frames)
            assert labels['contact'].shape == (len(frames), 20)
    with np.load(canonical / 'semantic_surfaces20.npz') as surfaces:
        assert len(surfaces['names']) == 20
        assert np.all((surfaces['groups'] >= 0).any(1))
    control = json.loads((canonical / 'control.json').read_text())
    assert all(
        len(control[k]) == model.nu
        for k in ['default_q', 'action_scale', 'target_lower', 'target_upper']
    )
    return dict(
        frames=len(frames),
        nq=model.nq,
        nv=model.nv,
        nu=model.nu,
        finger_dofs=sum(map(len, groups)),
        reference_hz=hz,
        contract_passed=True,
        palm_audit=palm_audit,
    )
