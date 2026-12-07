# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved. See ../SPIDER_LICENSE.
import mujoco
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


class BoundedIK:
    def linear_bounds(self, x):
        if not len(self.control):
            return []
        return [
            LinearConstraint(
                self.control,
                self.ctrl_bounds[:, 0] - self.control @ x,
                self.ctrl_bounds[:, 1] - self.control @ x,
            )
        ]

    def project(self, x, lower, upper):
        x = np.clip(x, lower, upper)
        if not len(self.control):
            return x
        result = minimize(
            lambda y: 0.5 * np.dot(y - x, y - x),
            x,
            jac=lambda y: y - x,
            method="SLSQP",
            bounds=Bounds(lower, upper),
            constraints=[
                LinearConstraint(
                    self.control, self.ctrl_bounds[:, 0], self.ctrl_bounds[:, 1]
                )
            ],
            options={"maxiter": 60, "ftol": 1e-12},
        )
        return result.x

    def point_jacobian(self, data, point, body):
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, jac, None, point, body)
        return jac[:, self.vadr]

    def solve(self, initial_pose, targets, contact=None, previous=None):
        model = self.model
        data = mujoco.MjData(model)
        data.qpos[:] = initial_pose
        data.mocap_pos[self.mocap_ids] = targets[:, :3]
        data.mocap_quat[self.mocap_ids] = targets[:, 3:]
        if contact is not None:
            for k, mid in enumerate(self.probe_mocap):
                if mid >= 0:
                    data.mocap_pos[mid] = contact["world"][k]
        self.pin_objects(data, targets)
        lower, upper = self.lower.copy(), self.upper.copy()
        if previous is not None:
            lower = np.maximum(lower, previous[self.qadr] - self.frame_step)
            upper = np.minimum(upper, previous[self.qadr] + self.frame_step)
        data.qpos[self.qadr] = self.project(data.qpos[self.qadr], lower, upper)
        best = None
        trace = []
        for iteration in range(self.options.bounded_iterations):
            residual, jac, cj, cl, metrics = self.terms(
                data, targets, contact, previous
            )
            key = (
                not metrics["passed"],
                max(
                    0.0,
                    metrics["penetration_m"]
                    - self.options.penetration_tolerance,
                )
                if not metrics["passed"]
                else 0.0,
                metrics["score"],
            )
            if best is None or key < best[0]:
                best = key, dict(metrics, qpos=data.qpos.copy(), steps=iteration + 1)
            trace.append([iteration + 1, metrics["score"]])
            x = data.qpos[self.qadr].copy()
            hessian = jac.T @ jac + 1e-5 * np.eye(len(x))
            gradient = jac.T @ residual
            constraints = self.linear_bounds(x)
            if len(cj):
                constraints.append(LinearConstraint(cj, cl, np.inf))
            result = minimize(
                lambda dx, hessian=hessian, gradient=gradient: (
                    0.5 * dx @ hessian @ dx + gradient @ dx
                ),
                np.zeros(len(x)),
                jac=lambda dx, hessian=hessian, gradient=gradient: (
                    hessian @ dx + gradient
                ),
                method="SLSQP",
                bounds=Bounds(
                    np.maximum(lower - x, -self.step), np.minimum(upper - x, self.step)
                ),
                constraints=constraints,
                options={"maxiter": 40, "ftol": 1e-9},
            )
            dx = result.x

            if not result.success:
                recovery = minimize(
                    lambda dz, hessian=hessian, gradient=gradient: (
                        0.5 * dz @ hessian @ dz + gradient @ dz
                    ),
                    np.zeros(len(x)),
                    jac=lambda dz, hessian=hessian, gradient=gradient: (
                        hessian @ dz + gradient
                    ),
                    method="SLSQP",
                    bounds=Bounds(
                        np.maximum(lower - x, -self.step),
                        np.minimum(upper - x, self.step),
                    ),
                    constraints=self.linear_bounds(x),
                    options={"maxiter": 40, "ftol": 1e-9},
                )
                dx = recovery.x
            if np.linalg.norm(dx) < 1e-6:
                break
            accepted = False
            old_merit = (
                metrics["score"]
                + 1e7
                * max(
                    0.0,
                    metrics["penetration_m"]
                    - self.options.penetration_tolerance,
                )
                ** 2
            )
            for alpha in (1.0, 0.5, 0.25, 0.125):
                data.qpos[self.qadr] = np.clip(x + alpha * dx, lower, upper)
                _, _, _, _, trial = self.terms(data, targets, contact, previous)
                merit = (
                    trial["score"]
                    + 1e7
                    * max(
                        0.0,
                        trial["penetration_m"]
                        - self.options.penetration_tolerance,
                    )
                    ** 2
                )
                if merit < old_merit - 1e-9:
                    accepted = True
                    break
            if not accepted:
                data.qpos[self.qadr] = x
                break

        _, _, _, _, metrics = self.terms(data, targets, contact, previous)
        key = (
            not metrics["passed"],
            max(
                0.0,
                metrics["penetration_m"] - self.options.penetration_tolerance,
            )
            if not metrics["passed"]
            else 0.0,
            metrics["score"],
        )
        if best is None or key < best[0]:
            best = key, dict(metrics, qpos=data.qpos.copy(), steps=len(trace))
        output = best[1]
        output["trace"] = trace
        output["executed_steps"] = len(trace)
        return output
