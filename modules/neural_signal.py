
import numpy as np
import plotly.graph_objects as go
from scipy.integrate import solve_ivp


def simulate_action_potential(stimulus=10.0, duration=40.0):
    """
    Hodgkin-Huxley action potential simulation.
    Voltage is measured in mV and time in ms.
    """

    C = 1.0
    gNa, gK, gL = 120.0, 36.0, 0.3
    ENa, EK, EL = 50.0, -77.0, -54.387

    def alpha_m(v):
        x = v + 40.0
        return 1.0 if abs(x) < 1e-7 else 0.1 * x / (1 - np.exp(-x / 10))

    def beta_m(v):
        return 4.0 * np.exp(-(v + 65) / 18)

    def alpha_h(v):
        return 0.07 * np.exp(-(v + 65) / 20)

    def beta_h(v):
        return 1.0 / (1 + np.exp(-(v + 35) / 10))

    def alpha_n(v):
        x = v + 55.0
        return 0.1 if abs(x) < 1e-7 else 0.01 * x / (1 - np.exp(-x / 10))

    def beta_n(v):
        return 0.125 * np.exp(-(v + 65) / 80)

    def steady_state(v, alpha, beta):
        a = alpha(v)
        b = beta(v)
        return a / (a + b)

    v0 = -65.0
    m0 = steady_state(v0, alpha_m, beta_m)
    h0 = steady_state(v0, alpha_h, beta_h)
    n0 = steady_state(v0, alpha_n, beta_n)

    def model(t, y):
        v, m, h, n = y

        INa = gNa * (m ** 3) * h * (v - ENa)
        IK = gK * (n ** 4) * (v - EK)
        IL = gL * (v - EL)

        current = stimulus if 5.0 <= t <= 6.0 else 0.0

        dv = (current - INa - IK - IL) / C
        dm = alpha_m(v) * (1 - m) - beta_m(v) * m
        dh = alpha_h(v) * (1 - h) - beta_h(v) * h
        dn = alpha_n(v) * (1 - n) - beta_n(v) * n

        return [dv, dm, dh, dn]

    time = np.linspace(0, duration, 1200)

    solution = solve_ivp(
        model,
        (0, duration),
        [v0, m0, h0, n0],
        t_eval=time,
        method="RK45",
        max_step=0.05
    )

    return solution.t, solution.y[0]


def make_signal_figures(time_ms, voltage_mv, selected_time_ms=10.0):

    signal_fig = go.Figure()

    signal_fig.add_trace(go.Scatter(
        x=time_ms,
        y=voltage_mv,
        mode="lines",
        name="Membrane Voltage",
        line=dict(color="#42f5b0", width=3)
    ))

    signal_fig.add_vline(
        x=selected_time_ms,
        line_dash="dash",
        line_color="#00d9ff"
    )

    signal_fig.update_layout(
        title="Neural Action Potential",
        xaxis_title="Time (ms)",
        yaxis_title="Membrane Voltage (mV)",
        template="plotly_dark",
        paper_bgcolor="#080d12",
        plot_bgcolor="#080d12",
        height=420
    )

    # Simplified visual illustration of an axon.
    axon_x = np.linspace(0, 10, 100)
    axon_y = np.zeros(100)
    axon_z = np.zeros(100)

    position = np.clip(selected_time_ms / max(time_ms), 0, 1) * 10

    axon_fig = go.Figure()

    axon_fig.add_trace(go.Scatter3d(
        x=axon_x,
        y=axon_y,
        z=axon_z,
        mode="lines",
        line=dict(color="#42f5b0", width=12),
        name="Axon"
    ))

    axon_fig.add_trace(go.Scatter3d(
        x=[position],
        y=[0],
        z=[0],
        mode="markers",
        marker=dict(size=9, color="#00d9ff"),
        name="Signal Marker"
    ))

    axon_fig.update_layout(
        title="Signal Position - 3D Illustration",
        template="plotly_dark",
        paper_bgcolor="#080d12",
        height=420,
        scene=dict(
            bgcolor="#080d12",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False)
        )
    )

    return signal_fig, axon_fig
