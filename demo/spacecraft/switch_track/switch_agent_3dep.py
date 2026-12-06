import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# Example agent.
from typing import Tuple, List

import numpy as np
import cvxpy as cp
from scipy.integrate import ode, solve_ivp
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.linalg import expm, solve_continuous_are
import pickle
import os

from verse.agents import BaseAgent
from verse.parser import ControllerIR
import random 
import plotly.graph_objects as go

n = 0.0012 # constant equal to (\mu/r_e^3)^{-3}
omega_e = np.array([[0, 0, n]]).T # set angular momentum of chief to be constant pointing in the inertial z-axis
J = np.diag([0.001, 0.001, 0.002]) # modeling a 1U cubesat
K = np.linalg.inv(J)
m = 10000 # mass of satellite 
q = 200              # bounding boxes: inside
r = 50               # outside
M = 1000  # for big-M disjunction 
# u_max = 100 # to cap how large the input can be (note that due to the effect of mass, the actual input is limited to 0.01 m/s^2)
u_max = 25
Q = np.diag([100, 100, 100, 1, 1, 1])  # cost function for state -- high on positional error 
R = 0.01 * np.eye(3) # try smaller penalty on control for tracking gain 
ry = 75
r_inner = ry - 20 
x0_nmt = np.array([0, ry, 0, n/2*ry, 0, 0])
x0_inner = np.array([0, r_inner, 0, n/2*r_inner, 0, 0])
x0_nmt_ahead = np.array( [ 8.91431, 72.85074,  0.     ,  0.04371, -0.02139,  0.     ]) # these are both the same amount ahead [ 8.91431, 72.85074,  0.     ,  0.04371, -0.02139,  0.     ]
x0_inner_ahead = np.array([ 6.53691, 53.42363,  0.     ,  0.03205, -0.01569,  0.     ]) # [ 6.53691, 53.42363,  0.     ,  0.03205, -0.01569,  0.     ]
x0_nmt_aheader = np.array([37.51233, -0.111  ,  0.     , -0.00007, -0.09003,  0.     ])
x0_inner_aheader = np.array([27.50049, -0.0804 ,  0.     , -0.00005, -0.066  ,  0.     ])

u_limit = 25
# u_limit = 50
filename = os.path.join(_HERE, "refs3.pkl")
filename_ahead = os.path.join(_HERE, "refs3_ahead.pkl")
filename_inner = os.path.join(_HERE, "refs3_ra.pkl")
filename_ahead_inner = os.path.join(_HERE, "refs3_ahead_ra.pkl")
filename_aheader = os.path.join(_HERE, "refs3_aheader.pkl")
filename_aheader_inner = os.path.join(_HERE, "refs3_aheader_ra.pkl")
filenames = {'deputy': filename, 'deputy_ahead': filename_ahead, 'deputy_aheader': filename_aheader}
filename_inners = {'deputy': filename_inner, 'deputy_ahead': filename_ahead_inner, 'deputy_aheader': filename_aheader_inner}
x0_nmts = {'deputy': x0_nmt, 'deputy_ahead': x0_nmt_ahead, 'deputy_aheader': x0_nmt_aheader}
x0_inners = {'deputy': x0_inner, 'deputy_ahead': x0_inner_ahead, 'deputy_aheader': x0_inner_aheader}

max_tol = 1


A = np.array([
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [3*n**2, 0, 0, 0, 2*n, 0],
        [0, 0, 0, -2*n, 0, 0],
        [0, 0, -n**2, 0, 0, 0]
        ])
B = np.vstack([np.zeros((3, 3)), np.eye(3)/m])

S = solve_continuous_are(A, B, Q, R)
g = np.linalg.inv(R) @ B.T @ S # 3x3 x 3x6 x 6x6 -> 3x6 (g@(x_ref-x)+u_ref -- 3x6 x 6x6 + 3x3 good)

class OrbitalAgent(BaseAgent):
    def __init__(self, id, code=None, file_name=None):
        super().__init__(id, code, file_name)
    
    @staticmethod
    def dynamics(t, state):
        """
        Just for reference, should not be used to generate trajectory
        """
        x, y, z, vx, vy, vz, hx, hy, hz, hvx, hvy, hvz = state
        vx_dot = 3*(n**2)*x + 2*n*vy
        vy_dot = -2*n*vx
        vz_dot = -(n**2)*z
        hvx_dot = 3*(n**2)*hx + 2*n*hvy
        hvy_dot = -2*n*hvx
        hvz_dot = -(n**2)*hz
        # hvx_dot = 3*(n**2)*hx + 2*n*hvy
        # hvy_dot = -2*n*hvx
        # hvz_dot = -(n**2)*hz

        return [vx, vy, vz, vx_dot, vy_dot, vz_dot, # 0-5
                hvx, hvy, hvz, hvx_dot, hvy_dot, hvz_dot, #6-11
                ]

    @staticmethod
    def discretize_dynamics(dt: float) -> Tuple[np.ndarray, np.ndarray]:
        M_aug = np.zeros((9, 9))
        M_aug[:6, :6] = A
        M_aug[:6, 6:] = B
        exp_M = expm(M_aug * dt)
        return exp_M[:6, :6], exp_M[:6, 6:] # A, B
    
    @staticmethod
    def compute_ref(dt: float, x0: np.ndarray, x_final: np.ndarray, N: int = 20, tol: float = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        For time being, just tries to go to exact final state instead of somewhere on the outer parking orbit 
        """
        # need dt * N = T
        x = [cp.Variable(6) for _ in range(N + 1)]
        u = [cp.Variable(3) for _ in range(N)]

        # Binary variables for square exclusion
        # z = cp.Variable(4, boolean=True)

        constraints = []

        # Initial condition
        constraints.append(x[0] == x0)

        # need dt * N = T
        x = [cp.Variable(6) for _ in range(N + 1)]
        u = [cp.Variable(3) for _ in range(N)]

        constraints = []

        # Initial condition
        constraints.append(x[0] == x0)

        # Dynamics
        A_d, B_d = OrbitalAgent.discretize_dynamics(dt)
        for k in range(N):
            constraints.append(x[k+1] == A_d @ x[k] + B_d @ u[k])
            constraints += [cp.abs(u[k]) <= u_max]  # Elementwise control constraint
            # constraints.append(cp.norm(u[k]) <= u_max) 

        for i in range(6):
            if i//3 == 0:
                constraints.append(x[N][i] >= x_final[i]-tol) # use if unable to fully steer towards 0  
                constraints.append(x[N][i] <= x_final[i]+tol) # use if unable to fully steer towards 0  
            else:
                constraints.append(x[N][i] >= x_final[i]-tol/100) # use if unable to fully steer towards 0  
                constraints.append(x[N][i] <= x_final[i]+tol/100) # use if unable to fully steer towards 0  


        objective = cp.Minimize(cp.sum([cp.norm1(u_k) for u_k in u])) # this doesn't need to exist
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.HIGHS)

        if prob.status in ["optimal", "optimal_inaccurate"]:
            # print("Found a feasible trajectory.")
            x_sol = np.array([xk.value for xk in x])
            u_sol = np.array([uk.value for uk in u])
            return x_sol, u_sol
        else:
            # print("No feasible solution found.")
            raise Exception('No reference trajectory found')

    @staticmethod
    def compute_ref_nmt(dt: float, x0: np.ndarray = x0_nmt, N: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        Use a given NMT as a reference trajectory instead of solving for one
        """
        T = dt*N
        t_eval = np.linspace(0, N*dt, N+1)
        sol = solve_ivp((lambda t, x: A @ x), [0, T], x0, t_eval=t_eval, method='RK45')
        x_ref = sol.y.T 
        u_ref = np.zeros((N, 3))
        return x_ref, u_ref

    @staticmethod
    def compute_x_ref_t(t: float, t_k: float, x_k: np.ndarray, u_k: np.ndarray) -> np.ndarray: # k is some index between [0, N-1]
        """
        Computes the exact x_ref(t) using the fact that for a given index k, we start at x_k and u_k is constant
        """
        delta = t - t_k
        n = A.shape[0]
        m = B.shape[1]

        # Augmented matrix exponential
        M = np.zeros((n + m, n + m))
        M[:n, :n] = A
        M[:n, n:] = B
        M_exp = expm(M * delta) # van loan's method

        Phi = M_exp[:n, :n]
        Gamma = M_exp[:n, n:]

        return Phi @ x_k + Gamma @ u_k

    @staticmethod
    def x_ref_fn(t: float, dt: float, x_sol: np.ndarray, u_sol: np.ndarray):
        # Assumes t is within [0, T]
        k = int(t // dt) # since N*dt = T, each t \in [0, T] corresponds to a specific starting index x_k and input u_k where all times [0, dt) should correspond to x_0, u_0, ..., etc. up to [T-dt, T)
        return OrbitalAgent.compute_x_ref_t(t, k * dt, x_sol[k], u_sol[k])

    @staticmethod
    def u_ref_fn(t: float, dt: float, u_sol: np.ndarray):
        k = int(t // dt) # assume t within [0, T]
        if k>=len(u_sol):
            u_sol[-1]
        return u_sol[k]

    def simulate_tracking(x0: np.ndarray, x_ref_fn, u_ref_fn, T: float, dt: float, time_step: float, x_sol: np.ndarray, u_sol: np.ndarray):
        def ode(t, x):
            true_x, hat_x = x[:6], x[6:]
            x_ref = x_ref_fn(t, dt, x_sol, u_sol)
            u_ref = u_ref_fn(t, dt, u_sol)
            u = u_ref + g @ (x_ref - hat_x)

            u_mag = np.linalg.norm(u) # clamping input
            try:
                if u_mag > u_limit:
                    u = u * u_limit/u_mag
            except:
                u_mag = np.inf

            dot_x = A @ true_x + B @ u
            dot_hat_x = A @ hat_x + B @ u
            return np.concatenate([dot_x, dot_hat_x])

        t_eval = np.arange(0, T+time_step, time_step)
        sol = solve_ivp(ode, [0, T], x0, t_eval=t_eval, method='Radau')
        return sol.t, sol.y.T  # Return times and x(t)

    # def TC_simulate(self, mode, initial_condition, time_horizon, time_step, map=None):
    #     time_horizon = float(time_horizon)
    #     number_points = int(np.ceil(time_horizon / time_step))
    #     t = [round(i * time_step, 10) for i in range(0, number_points)]
    #     init = initial_condition
    #     trace = [[0]+list(init)]
    #     for i in range(len(t)):
    #         r = ode(self.dynamics)
    #         r.set_initial_value(init)
    #         res: np.ndarray = r.integrate(r.t + time_step) # pretty sure r.t is always 0 but confirm later
    #         init = res.flatten().tolist()
    #         trace.append([t[i] + time_step] + init)
    #     return np.array(trace)
    
    def TC_simulate(self, mode, initialSet, time_horizon, time_step, map=None):
        # TODO: currently normal dryvr will error out due to increasing uncertainty in the timer parameters -- instead keep track of time using some gloabl instead based on time horizon
        # specifically, issue is that start_idx based on start time can be less than T/dt
        x0 = initialSet
        track_mode = mode[-1]
        T = time_horizon
        dt = 10
        N = int(np.ceil(T/dt))
        priority = initialSet[-1]
        prox_modes = initialSet[-2]
        mode
        """
        recall, last variable is a dummy variable, shift everything one to the left
        """
        start_time = int(initialSet[-3]) # one variable holder for the prox_modes
        po_timer_start_time = int(initialSet[-4])
        timer_start_time = int(initialSet[-5])
        # N = 20
        # dt = T/N
        # x_sol, u_sol = OrbitalAgent.compute_ref(dt, x0[6:], N)

        x_sol, u_sol = None, None
        for cur_agent in filenames: 
            if not os.path.exists(filenames[cur_agent]):
                x_sol, u_sol = OrbitalAgent.compute_ref_nmt(dt, x0_nmts[cur_agent], N=N)
                with open(filenames[cur_agent], 'wb') as f:
                    pickle.dump((x_sol, u_sol), f)
            if not os.path.exists(filename_inners[cur_agent]):
                x_sol, u_sol = OrbitalAgent.compute_ref_nmt(dt, x0_inners[cur_agent], N=N)
                with open(filename_inners[cur_agent], 'wb') as f:
                    pickle.dump((x_sol, u_sol), f)

        if track_mode == 'NMT':
            # start_idx = int(start_time//dt) # may need to fine tune indexing
            start_idx = -int(T//dt)-1
            file = filenames[self.id] # maybe put an exception here if agent id not in dict
            with open(file, 'rb') as f:
                full_x_sol, full_u_sol = pickle.load(f)
                x_sol, u_sol = full_x_sol[start_idx:], full_u_sol[start_idx:] 
        elif track_mode == 'Inner': # figure out a way to do nothing while mode[0] isn't passive
            start_idx = -int(T//dt)-1
            f_inner = filename_inners[self.id]
            x_sample, u_sample = None, None
            with open(f_inner, 'rb') as f:
                full_x_sol, full_u_sol = pickle.load(f)
                x_sol, u_sol = full_x_sol[start_idx:], full_u_sol[start_idx:] 
                x_sample, u_sample = x_sol, u_sol
                x_final = x_sol[-1]
                x_sol, u_sol = None, None
                hat_x = np.array(x0[:6]) - np.array(x0[12:18])
                tol = 0
                while tol <= max_tol:
                    try: 
                        x_sol, u_sol = OrbitalAgent.compute_ref(dt, hat_x, x_final, N)
                        break
                    except:
                        tol += 0.1
                        # raise Exception('MPC unable to find solution')
                if x_sol is None:
                    print('MPC unable to find solution, revert to simple LQR')
                    x_sol, u_sol = x_sample, u_sample
                    # raise Exception('MPC unable to find solution')
        else:
            raise Exception(f"Unexpected mode: {track_mode}")

        u_sol = np.vstack([u_sol, u_sol[-1]]) # holding last input 
        x_ref_fn, u_ref_fn = OrbitalAgent.x_ref_fn, OrbitalAgent.u_ref_fn
        hat_x = np.array(x0[:6]) - np.array(x0[12:18]) # don't use hx directly, compute it from hx = x - e
        ts, trace = OrbitalAgent.simulate_tracking(np.concatenate((x0[:6], hat_x)), x_ref_fn, u_ref_fn, T, dt, time_step, x_sol, u_sol) # does it matter that I'm doing it like this (all at once) instead of iteratively (how TC_sim is traditionally done)
        # timed_trace = np.concatenate((ts.reshape(-1, 1), trace), axis=1)
        error = trace[:,6:] - trace[:,:6]
        timed_trace = np.concatenate((ts.reshape(-1, 1), trace, error, 
                                ts.reshape(-1, 1)+int(timer_start_time), ts.reshape(-1, 1)+int(po_timer_start_time), ts.reshape(-1, 1)+int(start_time), 
                                np.zeros((len(ts),1))+prox_modes, np.full((len(ts), 1), priority)), axis=1)

        return timed_trace

filename_obs = os.path.join(_HERE, "refs3_obs.pkl")
filename_obs_inner = os.path.join(_HERE, "refs3_obs_ra.pkl")
x0_obs = x0_nmt # proof of concept, deputy shouldn't ever be able to get inside
x0_obs_inner = x0_inner

class SimpleTrackingOrbitalAgent(BaseAgent):
    def __init__(self, id, code=None, file_name=None):
        self.decision_logic: ControllerIR = ControllerIR.empty()
        self.id = id
        self.init_cont = None 
        self.init_disc = None
        self.static_parameters = None 
        self.uncertain_parameters = None

    @staticmethod
    def dynamics(t, state):
        """
        Just for reference, should not be used to generate trajectory
        """
        x, y, z, vx, vy, vz = state
        vx_dot = 3*(n**2)*x + 2*n*vy
        vy_dot = -2*n*vx
        vz_dot = -(n**2)*z

        return [vx, vy, vz, vx_dot, vy_dot, vz_dot, # 0-5
                ]

    @staticmethod
    def discretize_dynamics(dt: float) -> Tuple[np.ndarray, np.ndarray]:
        M_aug = np.zeros((9, 9))
        M_aug[:6, :6] = A
        M_aug[:6, 6:] = B
        exp_M = expm(M_aug * dt)
        return exp_M[:6, :6], exp_M[:6, 6:] # A, B
    
    @staticmethod
    def compute_ref(dt: float, x0: np.ndarray, x_final: np.ndarray, N: int = 20, tol: float = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        For time being, just tries to go to exact final state instead of somewhere on the outer parking orbit 
        """
        # need dt * N = T
        x = [cp.Variable(6) for _ in range(N + 1)]
        u = [cp.Variable(3) for _ in range(N)]

        # Binary variables for square exclusion
        # z = cp.Variable(4, boolean=True)

        constraints = []

        # Initial condition
        constraints.append(x[0] == x0)

        # need dt * N = T
        x = [cp.Variable(6) for _ in range(N + 1)]
        u = [cp.Variable(3) for _ in range(N)]

        constraints = []

        # Initial condition
        constraints.append(x[0] == x0)

        # Dynamics
        A_d, B_d = OrbitalAgent.discretize_dynamics(dt)
        for k in range(N):
            constraints.append(x[k+1] == A_d @ x[k] + B_d @ u[k])
            constraints += [cp.abs(u[k]) <= u_max]  # Elementwise control constraint
            # constraints.append(cp.norm(u[k]) <= u_max) 

        for i in range(6):
            if i//3 == 0:
                constraints.append(x[N][i] >= x_final[i]-tol) # use if unable to fully steer towards 0  
                constraints.append(x[N][i] <= x_final[i]+tol) # use if unable to fully steer towards 0  
            else:
                constraints.append(x[N][i] >= x_final[i]-tol/100) # use if unable to fully steer towards 0  
                constraints.append(x[N][i] <= x_final[i]+tol/100) # use if unable to fully steer towards 0  


        objective = cp.Minimize(cp.sum([cp.norm1(u_k) for u_k in u])) # this doesn't need to exist
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.HIGHS)

        if prob.status in ["optimal", "optimal_inaccurate"]:
            # print("Found a feasible trajectory.")
            x_sol = np.array([xk.value for xk in x])
            u_sol = np.array([uk.value for uk in u])
            return x_sol, u_sol
        else:
            # print("No feasible solution found.")
            raise Exception('No reference trajectory found')

    @staticmethod
    def compute_ref_nmt(dt: float, x0: np.ndarray = x0_nmt, N: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        Use a given NMT as a reference trajectory instead of solving for one
        """
        T = dt*N
        t_eval = np.linspace(0, N*dt, N+1)
        sol = solve_ivp((lambda t, x: A @ x), [0, T], x0, t_eval=t_eval, method='RK45')
        x_ref = sol.y.T 
        u_ref = np.zeros((N, 3))
        return x_ref, u_ref

    @staticmethod
    def compute_x_ref_t(t: float, t_k: float, x_k: np.ndarray, u_k: np.ndarray) -> np.ndarray: # k is some index between [0, N-1]
        """
        Computes the exact x_ref(t) using the fact that for a given index k, we start at x_k and u_k is constant
        """
        delta = t - t_k
        n = A.shape[0]
        m = B.shape[1]

        # Augmented matrix exponential
        M = np.zeros((n + m, n + m))
        M[:n, :n] = A
        M[:n, n:] = B
        M_exp = expm(M * delta) # van loan's method

        Phi = M_exp[:n, :n]
        Gamma = M_exp[:n, n:]

        return Phi @ x_k + Gamma @ u_k

    @staticmethod
    def x_ref_fn(t: float, dt: float, x_sol: np.ndarray, u_sol: np.ndarray):
        # Assumes t is within [0, T]
        k = int(t // dt) # since N*dt = T, each t \in [0, T] corresponds to a specific starting index x_k and input u_k where all times [0, dt) should correspond to x_0, u_0, ..., etc. up to [T-dt, T)
        return OrbitalAgent.compute_x_ref_t(t, k * dt, x_sol[k], u_sol[k])

    @staticmethod
    def u_ref_fn(t: float, dt: float, u_sol: np.ndarray):
        k = int(t // dt) # assume t within [0, T]
        if k>=len(u_sol):
            u_sol[-1]
        return u_sol[k]

    @staticmethod
    def simulate_tracking(x0: np.ndarray, x_ref_fn, u_ref_fn, T: float, dt: float, time_step: float, x_sol: np.ndarray, u_sol: np.ndarray):
        def ode(t, x):
            x_ref = x_ref_fn(t, dt, x_sol, u_sol)
            u_ref = u_ref_fn(t, dt, u_sol)
            u = u_ref + g @ (x_ref - x)

            u_mag = np.linalg.norm(u) # clamping input
            try:
                if u_mag > u_limit:
                    u = u * u_limit/u_mag
            except:
                u_mag = np.inf

            dot_x = A @ x + B @ u
            return dot_x

        t_eval = np.arange(0, T+time_step, time_step)
        sol = solve_ivp(ode, [0, T], x0, t_eval=t_eval, method='Radau')
        return sol.t, sol.y.T  # Return times and x(t)
    
    def TC_simulate(self, mode, initialSet, time_horizon, time_step, map=None):
        # TODO: currently normal dryvr will error out due to increasing uncertainty in the timer parameters -- instead keep track of time using some gloabl instead based on time horizon
        # specifically, issue is that start_idx based on start time can be less than T/dt
        x0 = initialSet
        track_mode = mode[0]
        T = time_horizon
        dt = 10
        N = int(np.ceil(T/dt))

        x_sol, u_sol = None, None
        if not os.path.exists(filename_obs):
            x_sol, u_sol = OrbitalAgent.compute_ref_nmt(dt, N=N) # generates ref trajectory for entire run due to not doing MILP
            with open(filename_obs, 'wb') as f:
                pickle.dump((x_sol, u_sol), f)
        if not os.path.exists(filename_obs_inner):
            x_sol, u_sol = OrbitalAgent.compute_ref_nmt(dt, x0_inner, N=N) # generates ref trajectory for entire run due to not doing MILP
            with open(filename_obs_inner, 'wb') as f:
                pickle.dump((x_sol, u_sol), f)

        if track_mode == 'NMT':
            start_idx = -int(T//dt)-1
            with open(filename_obs, 'rb') as f:
                full_x_sol, full_u_sol = pickle.load(f)
                x_sol, u_sol = full_x_sol[start_idx:], full_u_sol[start_idx:] 
        elif track_mode == 'Inner': # figure out a way to do nothing while mode[0] isn't passive
            start_idx = -int(T//dt)-1
            with open(filename_obs_inner, 'rb') as f:
                full_x_sol, full_u_sol = pickle.load(f) # just use LQR
                x_sol, u_sol = full_x_sol[start_idx:], full_u_sol[start_idx:] 
                # x_final = x_sol[-1]
                # x_sol, u_sol = None, None
                # hat_x = np.array(x0[:6]) - np.array(x0[12:18])
                # tol = 0
                # while tol <= max_tol:
                #     try: 
                #         x_sol, u_sol = OrbitalAgent.compute_ref(dt, hat_x, x_final, N)
                #         break
                #     except:
                #         tol += 0.1
                #         # raise Exception('MPC unable to find solution')
                # if x_sol is None:
                #     raise Exception('MPC unable to find solution')
        else:
            raise Exception(f"Unexpected mode: {track_mode}")

        u_sol = np.vstack([u_sol, u_sol[-1]]) # holding last input 
        x_ref_fn, u_ref_fn = OrbitalAgent.x_ref_fn, OrbitalAgent.u_ref_fn
        # hat_x = np.array(x0[:6]) - np.array(x0[12:18]) # don't use hx directly, compute it from hx = x - e
        # ts, trace = OrbitalAgent.simulate_tracking(np.concatenate((x0[:6], hat_x)), x_ref_fn, u_ref_fn, T, dt, time_step, x_sol, u_sol) 
        ts, trace = SimpleTrackingOrbitalAgent.simulate_tracking(x0, x_ref_fn, u_ref_fn, T, dt, time_step, x_sol, u_sol) 
        # error = trace[:,6:] - trace[:,:6]
        timed_trace = np.concatenate((ts.reshape(-1, 1), trace), axis=1)

        return timed_trace
    
class OpenOrbitalAgent(BaseAgent):
    def __init__(self, id, code=None, file_name=None):
        self.decision_logic: ControllerIR = ControllerIR.empty()
        self.id = id
        self.init_cont = None 
        self.init_disc = None
        self.static_parameters = None 
        self.uncertain_parameters = None
    
    @staticmethod
    def dynamics(t, state):
        """
        Just for reference, should not be used to generate trajectory
        """
        x, y, z, vx, vy, vz, hx, hy, hz, hvx, hvy, hvz = state
        vx_dot = 3*(n**2)*x + 2*n*vy
        vy_dot = -2*n*vx
        vz_dot = -(n**2)*z
        hvx_dot = 3*(n**2)*hx + 2*n*hvy
        hvy_dot = -2*n*hvx
        hvz_dot = -(n**2)*hz
        # hvx_dot = 3*(n**2)*hx + 2*n*hvy
        # hvy_dot = -2*n*hvx
        # hvz_dot = -(n**2)*hz

        return [vx, vy, vz, vx_dot, vy_dot, vz_dot, # 0-5
                hvx, hvy, hvz, hvx_dot, hvy_dot, hvz_dot, #6-11
                ]
    
    def TC_simulate(self, mode, initial_condition, time_horizon, time_step, map=None):
        time_horizon = float(time_horizon)
        number_points = int(np.ceil(time_horizon / time_step))
        t = [round(i * time_step, 10) for i in range(0, number_points)]
        init = initial_condition
        trace = [[0]+list(init)]

        for i in range(len(t)):
            r = ode(self.dynamics)
            r.set_initial_value(init)
            res: np.ndarray = r.integrate(r.t + time_step) # pretty sure r.t is always 0 but confirm later
            init = res.flatten().tolist()
            trace.append([t[i] + time_step] + init)
        
        return np.array(trace)

class SimpleOrbtialAgent(BaseAgent):
    def __init__(self, id, code=None, file_name=None):
        self.decision_logic: ControllerIR = ControllerIR.empty()
        self.id = id
        self.init_cont = None 
        self.init_disc = None
        self.static_parameters = None 
        self.uncertain_parameters = None
    
    @staticmethod
    def dynamics(t, state):
        """
        Just for reference, should not be used to generate trajectory
        """
        x, y, z, vx, vy, vz = state
        vx_dot = 3*(n**2)*x + 2*n*vy
        vy_dot = -2*n*vx
        vz_dot = -(n**2)*z
        # hvx_dot = 3*(n**2)*hx + 2*n*hvy
        # hvy_dot = -2*n*hvx
        # hvz_dot = -(n**2)*hz

        return [vx, vy, vz, vx_dot, vy_dot, vz_dot]
    
    def TC_simulate(self, mode, initial_condition, time_horizon, time_step, map=None):
        time_horizon = float(time_horizon)
        number_points = int(np.ceil(time_horizon / time_step))
        t = [round(i * time_step, 10) for i in range(0, number_points)]
        init = initial_condition
        trace = [[0]+list(init)]

        for i in range(len(t)):
            r = ode(self.dynamics)
            r.set_initial_value(init)
            res: np.ndarray = r.integrate(r.t + time_step) # pretty sure r.t is always 0 but confirm later
            init = res.flatten().tolist()
            trace.append([t[i] + time_step] + init)
        
        return np.array(trace)

if __name__ == "__main__":
    T = 1500
    time_step = 1
    N = 10 # this is a hyperparameter to determine the number of intervals to separate the continuous trajectory into
    dt = T/N
    # x0 = np.zeros(12)
    base = [10,20,0,1,2,0]
    # x0 = np.array([0 for _ in range(6)] + [np.random.rand()-0.5 for _ in range(6)])
    # x0 = np.array(base+base)
    x0 = np.array(base + [np.random.rand()-0.5+base[i] for i in range(6)])
    x_sol, u_sol = OrbitalAgent.compute_ref(dt, x0[6:], N) # compute based on estimated state
    u_sol = np.vstack([u_sol, u_sol[-1]]) # holding last input 
    x_ref_fn, u_ref_fn = OrbitalAgent.x_ref_fn, OrbitalAgent.u_ref_fn
    ts, trace = OrbitalAgent.simulate_tracking(x0, x_ref_fn, u_ref_fn, T, dt, time_step, x_sol, u_sol)
    # print(trace)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trace[:, 0],
            y=trace[:,1],
            mode="lines",
            line_color="#0000CC",
            showlegend=False,
    ))
    fig.add_trace(
        go.Scatter(
            x=trace[:, 6],
            y=trace[:,7],
            mode="lines",
            line_color="#CC0000",
            showlegend=False,
    ))
    fig.add_trace(
        go.Scatter(
            x=x_sol[:, 0],
            y=x_sol[:,1],
            mode="lines",
            line_color="#000000",
            showlegend=False,
    ))
    fig.show()