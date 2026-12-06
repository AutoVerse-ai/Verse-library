"""Quadrotor models and the low-level controller.

Two models share one interface, ``step(x7, p, v, cmd, dt) -> (x7, p, v)``, where x7 holds the model's internal state:

* ``FullQuad``: the 13-state rigid body (position, velocity, unit quaternion w-x-y-z, body rates) with total thrust
  and body torques as inputs, closed by the geometric SE3 controller of Lee, Leok and McClamroch (2010).
  x7 = (qw, qx, qy, qz, wx, wy, wz).
* ``ReducedQuad``: a point mass whose acceleration follows the SE3 outer loop's command through a first-order lag
  with time constant ``tau`` (the closed attitude loop). x7 = (ax, ay, az, yaw, 0, 0, 0).

Both saturate the commanded force at the motors' maximum thrust, giving up horizontal force before vertical.
Parameters are those of the A2RL 250 mm racing quadrotor in FalconGym (``QuadrotorConfig.a2rl``).
"""
from dataclasses import dataclass

import numpy as np

G = 9.81
E3 = np.array([0.0, 0.0, 1.0])


@dataclass
class QuadParams:
    mass: float = 0.5  # kg
    J: tuple = (4e-3, 4e-3, 8e-3)  # kg m^2
    max_thrust: float = 14.0  # N, 4 x 3.5 N
    max_torque_xy: float = 0.44  # N m
    max_torque_z: float = 0.056  # N m
    radius: float = 0.18  # m, collision radius of the airframe with props
    kp: tuple = (10.0, 10.0, 12.0)  # SE3 gains of FalconGym's a2rl SE3Controller
    kd: tuple = (3.0, 3.0, 4.0)
    kR: tuple = (5.0, 5.0, 4.0)
    kW: tuple = (0.3, 0.3, 0.2)
    tau: float = 0.06  # s, attitude-loop lag of the reduced model


@dataclass
class Command:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: float


def outer_force(p, v, cmd: Command, P: QuadParams) -> np.ndarray:
    """SE3 position loop: desired force in the world frame, saturated at max thrust (vertical kept first)."""
    ep = np.clip(p - cmd.position, -2.0, 2.0)
    ev = v - cmd.velocity
    F = -np.array(P.kp) * ep - np.array(P.kd) * ev + P.mass * cmd.acceleration + P.mass * G * E3
    Fmax = 0.95 * P.max_thrust
    F[2] = np.clip(F[2], 0.2 * P.mass * G, Fmax)
    h = np.hypot(F[0], F[1])
    hmax = np.sqrt(max(Fmax ** 2 - F[2] ** 2, 0.0))
    if h > hmax:
        F[:2] *= hmax / h
    return F


def quat_to_rot(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


class FullQuad:
    name = "full"

    def __init__(self, P: QuadParams = QuadParams(), dt_inner: float = 0.004):
        self.P, self.dt_inner = P, dt_inner
        self.J = np.array(P.J)

    def initial(self, yaw: float) -> np.ndarray:
        return np.concatenate([yaw_quat(yaw), np.zeros(3)])

    def camera_axis(self, x7) -> np.ndarray:
        return quat_to_rot(x7[:4])[:, 0]

    def control(self, p, v, q, w, cmd: Command):
        P = self.P
        F = outer_force(p, v, cmd, P)
        R = quat_to_rot(q)
        b3d = F / np.linalg.norm(F)
        b1c = np.array([np.cos(cmd.yaw), np.sin(cmd.yaw), 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= np.linalg.norm(b2d)
        Rd = np.column_stack([np.cross(b2d, b3d), b2d, b3d])
        eR = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        tau = -np.array(P.kR) * eR - np.array(P.kW) * w + np.cross(w, self.J * w)
        tau = np.clip(tau, [-P.max_torque_xy, -P.max_torque_xy, -P.max_torque_z],
                      [P.max_torque_xy, P.max_torque_xy, P.max_torque_z])
        T = float(np.clip(F @ R[:, 2], 0.0, P.max_thrust))
        return T, tau

    def _f(self, s, T, tau):
        v, q, w = s[3:6], s[6:10], s[10:13]
        R = quat_to_rot(q)
        dv = T / self.P.mass * R[:, 2] - G * E3
        qw, qx, qy, qz = q
        wx, wy, wz = w
        dq = 0.5 * np.array([-qx * wx - qy * wy - qz * wz, qw * wx + qy * wz - qz * wy,
                             qw * wy - qx * wz + qz * wx, qw * wz + qx * wy - qy * wx])
        dw = (tau - np.cross(w, self.J * w)) / self.J
        return np.concatenate([v, dv, dq, dw])

    def step(self, x7, p, v, cmd: Command, dt: float):
        s = np.concatenate([p, v, x7])
        n = max(1, int(round(dt / self.dt_inner)))
        h = dt / n
        for _ in range(n):
            T, tau = self.control(s[:3], s[3:6], s[6:10], s[10:13], cmd)  # zero-order hold over one inner step
            k1 = self._f(s, T, tau)
            k2 = self._f(s + h / 2 * k1, T, tau)
            k3 = self._f(s + h / 2 * k2, T, tau)
            k4 = self._f(s + h * k3, T, tau)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            s[6:10] /= np.linalg.norm(s[6:10])
        return s[6:13], s[:3], s[3:6]


class ReducedQuad:
    name = "reduced"

    def __init__(self, P: QuadParams = QuadParams(), dt_inner: float = 0.005):
        self.P, self.dt_inner = P, dt_inner

    def initial(self, yaw: float) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, yaw, 0.0, 0.0, 0.0])

    def camera_axis(self, x7) -> np.ndarray:
        return np.array([np.cos(x7[3]), np.sin(x7[3]), 0.0])

    def step(self, x7, p, v, cmd: Command, dt: float):
        a = x7[:3].copy()
        p, v = p.copy(), v.copy()
        n = max(1, int(round(dt / self.dt_inner)))
        h = dt / n
        for _ in range(n):
            a_cmd = outer_force(p, v, cmd, self.P) / self.P.mass - G * E3
            a = a + h * (a_cmd - a) / self.P.tau
            p = p + h * v + 0.5 * h * h * a
            v = v + h * a
        return np.array([a[0], a[1], a[2], cmd.yaw, 0.0, 0.0, 0.0]), p, v


MODELS = {"full": FullQuad, "reduced": ReducedQuad}
