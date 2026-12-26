import time
import numpy as np
import pybullet as p
import pybullet_data


class PyBulletCartPoleEnv:
    """
    Custom PyBullet Cart-Pole environment with discrete actions {0: Left, 1: Right}.
    State: [x, x_dot, theta, theta_dot]
    """

    def __init__(self, render=False, max_steps=500, force_mag=10.0):
        self.render_mode = render
        self.max_steps = max_steps
        self.force_mag = force_mag
        self.dt = 0.02  # 50 Hz control step

        # Termination thresholds (matching standard CartPole)
        self.x_threshold = 2.4
        self.theta_threshold_radians = 12.0 * np.pi / 180.0

        self.physics_client = p.connect(p.GUI if render else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.physics_client)
        self.cartpole_id = None
        self.step_count = 0

    def reset(self, init_range=0.05, seed=None):
        """
        Resets the cart-pole to a random initial state in [-init_range, init_range]^4.
        Using a narrow init_range (e.g., 0.02) vs. wide (e.g., 0.15) demonstrates covariate shift.
        """
        if seed is not None:
            np.random.seed(seed)

        p.resetSimulation(physicsClientId=self.physics_client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.physics_client)
        p.setTimeStep(self.dt, physicsClientId=self.physics_client)

        self.cartpole_id = p.loadURDF(
            "cartpole.urdf",
            basePosition=[0, 0, 0],
            useFixedBase=True,
            physicsClientId=self.physics_client,
        )

        # Remove default joint damping/motors so dynamics are clean
        for joint_idx in [0, 1]:
            p.setJointMotorControl2(
                self.cartpole_id,
                joint_idx,
                controlMode=p.VELOCITY_CONTROL,
                force=0,
                physicsClientId=self.physics_client,
            )

        state = np.random.uniform(low=-init_range, high=init_range, size=(4,))
        p.resetJointState(self.cartpole_id, 0, targetValue=state[0], targetVelocity=state[1], physicsClientId=self.physics_client)
        p.resetJointState(self.cartpole_id, 1, targetValue=state[2], targetVelocity=state[3], physicsClientId=self.physics_client)

        self.step_count = 0
        return self._get_state()

    def _get_state(self):
        x, x_dot, _, _ = p.getJointState(self.cartpole_id, 0, physicsClientId=self.physics_client)
        theta, theta_dot, _, _ = p.getJointState(self.cartpole_id, 1, physicsClientId=self.physics_client)
        return np.array([x, x_dot, theta, theta_dot], dtype=np.float32)

    def step(self, action):
        assert action in (0, 1), f"Invalid action {action}; expected 0 or 1."
        force = self.force_mag if action == 1 else -self.force_mag

        p.setJointMotorControl2(
            self.cartpole_id,
            0,
            controlMode=p.TORQUE_CONTROL,
            force=force,
            physicsClientId=self.physics_client,
        )
        p.stepSimulation(physicsClientId=self.physics_client)
        self.step_count += 1

        if self.render_mode:
            time.sleep(self.dt)

        state = self._get_state()
        x, _, theta, _ = state

        failed = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )
        truncated = self.step_count >= self.max_steps
        reward = 0.0 if failed else 1.0

        return state, reward, failed, truncated

    def close(self):
        p.disconnect(self.physics_client)


def expert_policy(state):
    """
    Analytical PD/LQR-inspired stabilizing controller for Cart-Pole.
    Returns discrete action 0 (left) or 1 (right).
    """
    x, x_dot, theta, theta_dot = state
    # Weighted state feedback: prioritize pole angle & angular velocity, plus gentle centering
    u = 1.0 * x + 1.5 * x_dot + 12.0 * theta + 3.0 * theta_dot
    return 1 if u > 0 else 0