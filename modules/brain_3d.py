import numpy as np
import plotly.graph_objects as go


BG = "#070b13"


def _brain_surface(side, resolution=72):
    """Detailed stylized cortical hemisphere with dense sulci/gyri relief."""
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0.10, np.pi - 0.10, resolution)
    U, V = np.meshgrid(u, v)

    # Two anatomically-inspired hemispheres with irregular cortical folds.
    theta = U + (0.10 * np.sin(3 * V))
    folds = (
        1.0
        + 0.050 * np.sin(8 * theta + 1.7 * np.cos(3 * V))
        + 0.034 * np.cos(13 * V - 2.2 * np.sin(5 * theta))
        + 0.022 * np.sin(17 * theta + 4.5 * V)
        + 0.012 * np.cos(23 * theta - 7 * V)
        + 0.008 * np.sin(31 * theta + 9 * V)
    )
    x = side * (0.105 + 0.79 * np.sin(V) * np.cos(theta) * folds)
    y = 1.00 * np.sin(V) * np.sin(theta) * folds
    z = 0.08 + 0.91 * np.cos(V) * folds
    return x, y, z


def _ellipsoid(center, scale, resolution=42):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    U, V = np.meshgrid(u, v)
    x = center[0] + scale[0] * np.sin(V) * np.cos(U)
    y = center[1] + scale[1] * np.sin(V) * np.sin(U)
    z = center[2] + scale[2] * np.cos(V)
    return x, y, z


def _surface(fig, center, scale, colors, name, opacity=1.0, resolution=42):
    x, y, z = _ellipsoid(center, scale, resolution)
    fig.add_trace(go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, colors[0]], [0.5, colors[1]], [1, colors[2]]],
        showscale=False, opacity=opacity, name=name,
        hoverinfo="skip",
        lighting=dict(ambient=0.42, diffuse=0.82, specular=0.72,
                      roughness=0.48, fresnel=0.22),
        lightposition=dict(x=100, y=140, z=180),
    ))


def create_brain(stimulus=70, animate=False, shock=False):
    """Interactive conceptual 3D brain. Stimulus controls a traveling luminous activation wave."""
    stimulus = float(np.clip(stimulus, 0, 100))
    intensity = stimulus / 100.0 if shock else 0.0
    rng = np.random.default_rng(27)
    fig = go.Figure()

    # Cortical hemispheres: high-resolution surfaces with pronounced gyri and sulci.
    cortex_colors = ["#401b48", "#a33c72", "#ffb1ca"] if intensity > .72 else ["#123e55", "#167f83", "#75e9d0"]
    for side, label in [(-1, "نیم‌کره چپ"), (1, "نیم‌کره راست")]:
        x, y, z = _brain_surface(side)
        phase = np.sin(np.linspace(0, 2*np.pi, x.shape[0]))[:, None]
        phase = np.broadcast_to(phase, x.shape)
        fig.add_trace(go.Surface(
            x=x, y=y, z=z, surfacecolor=phase,
            colorscale=[[0, cortex_colors[0]], [0.48, cortex_colors[1]], [1, cortex_colors[2]]],
            cmin=-1, cmax=1, showscale=False, opacity=0.98, name=label,
            hoverinfo="skip",
            lighting=dict(ambient=0.34, diffuse=0.88, specular=0.85,
                          roughness=0.42, fresnel=0.28),
            lightposition=dict(x=120, y=180, z=220),
        ))

    # Deep structures: corpus callosum, thalamus, hippocampi, cerebellum, brainstem.
    _surface(fig, (0, 0.02, -0.12), (0.23, 0.58, 0.20), ["#c28b43", "#f2c66d", "#fff0b0"], "جسم پینه‌ای", .95)
    _surface(fig, (0, 0.10, -0.20), (0.22, 0.27, 0.22), ["#8b4c91", "#c17acb", "#f0b9ef"], "تالاموس", .98)
    for side in (-1, 1):
        _surface(fig, (side*.25, -0.28, -0.40), (0.12, 0.34, 0.105), ["#8d4b32", "#d77b4c", "#ffc18b"], "هیپوکامپ", .98)
        _surface(fig, (side*.20, -0.08, -0.34), (0.10, 0.22, 0.11), ["#713e83", "#b36ac2", "#e6a7f0"], "آمیگدال", .95)

    # Cerebellum with many fine folia-like curved stripes.
    _surface(fig, (0, -0.82, -0.48), (0.48, 0.37, 0.29), ["#613a91", "#9d68cb", "#e3b8ff"], "مخچه", 1.0, 52)
    for k in range(19):
        yy = -1.10 + k * 0.030
        xx = np.linspace(-0.39, 0.39, 90)
        zz = -0.48 + 0.23*np.sqrt(np.clip(1-(xx/.49)**2, 0, 1)) + 0.012*np.sin(xx*35+k*.7)
        fig.add_trace(go.Scatter3d(x=xx, y=np.full_like(xx, yy), z=zz,
            mode="lines", line=dict(color="#e4c2ff", width=2), opacity=.52,
            hoverinfo="skip", showlegend=False))

    _surface(fig, (0, -0.43, -0.88), (0.19, 0.24, 0.45), ["#075d66", "#159d9c", "#8cf5df"], "ساقه مغز", 1.0)
    _surface(fig, (0, -0.48, -1.28), (0.095, 0.11, 0.34), ["#07515f", "#168a9b", "#83e8ef"], "نخاع نخاعی", 1.0)

    # Fine cortical sulcus lines: merged into one trace to reduce WebGL overhead.
    sul_x, sul_y, sul_z = [], [], []
    for side in (-1, 1):
        for j in range(18):
            phi = 0.28 + j * 0.14
            t = np.linspace(-1.15, 1.15, 72)
            theta = t + (j % 3) * .18
            v = np.full_like(t, phi) + .08*np.sin(t*4+j)
            fold = (1 + .05*np.sin(8*theta+1.7*np.cos(3*v))
                    + .034*np.cos(13*v-2.2*np.sin(5*theta))
                    + .022*np.sin(17*theta+4.5*v))
            xx = side*(.105 + .794*np.sin(v)*np.cos(theta)*fold*1.004)
            yy = 1.004*np.sin(v)*np.sin(theta)*fold
            zz = .08 + .915*np.cos(v)*fold
            sul_x.extend(xx.tolist()+[None]); sul_y.extend(yy.tolist()+[None]); sul_z.extend(zz.tolist()+[None])
    fig.add_trace(go.Scatter3d(x=sul_x, y=sul_y, z=sul_z, mode="lines",
        line=dict(color="#ffd2e2" if intensity > .65 else "#a6f7e7", width=1.5),
        opacity=.32, hoverinfo="skip", showlegend=False))

    # Cortical network nodes distributed over the folded surface.
    node_count = 112
    nodes = []
    for i in range(node_count):
        side = -1 if i < node_count//2 else 1
        theta = rng.uniform(0, 2*np.pi)
        phi = rng.uniform(.28, 2.78)
        fold = (1 + .05*np.sin(8*theta+1.7*np.cos(3*phi))
                + .034*np.cos(13*phi-2.2*np.sin(5*theta))
                + .022*np.sin(17*theta+4.5*phi))
        nodes.append((side*(.108+.797*np.sin(phi)*np.cos(theta)*fold),
                      1.005*np.sin(phi)*np.sin(theta)*fold,
                      .08+.916*np.cos(phi)*fold))
    nodes = np.asarray(nodes)

    # Network edges, including inter-hemispheric pathways.
    edges = set()
    for i in range(node_count):
        d = np.linalg.norm(nodes-nodes[i], axis=1)
        for j in np.argsort(d)[1:5]:
            if i != j:
                edges.add(tuple(sorted((i, int(j)))))
    for i in range(0, node_count//2, 2):
        edges.add(tuple(sorted((i, i+node_count//2))))
    edges = sorted(edges)

    # Edge traces are grouped to reduce rendering overhead while retaining fine detail.
    ex, ey, ez = [], [], []
    for i, j in edges:
        p, q = nodes[i], nodes[j]
        mid = (p+q)/2 + np.array([0, 0, .025])
        ex += [p[0], mid[0], q[0], None]
        ey += [p[1], mid[1], q[1], None]
        ez += [p[2], mid[2], q[2], None]
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
        line=dict(color="#46e8c2", width=2), opacity=.27,
        name="مسیرهای ارتباط عصبی", hoverinfo="skip"))

    # Node glow: activation changes from teal to bright amber/white with stimulus.
    node_colors = ["#35d9b4" if not shock else ("#fff4a8" if intensity > .65 else "#ffb347")] * node_count
    node_trace_index = len(fig.data)
    fig.add_trace(go.Scatter3d(x=nodes[:,0], y=nodes[:,1], z=nodes[:,2],
        mode="markers", marker=dict(size=4.2+intensity*2.5, color=node_colors,
        opacity=.98, line=dict(color="#ffffff", width=1.2)),
        name="گره‌های عصبی", hoverinfo="skip"))

    # Shock visualization: activate a dense subset of pathways and nodes.
    if shock:
        glow_ids = np.arange(node_count)
        glow_colors = ["#fff3a6" if (i % 3) else "#ff9f43" for i in glow_ids]
        fig.add_trace(go.Scatter3d(x=nodes[:,0], y=nodes[:,1], z=nodes[:,2],
            mode="markers", marker=dict(size=7.5, color=glow_colors, opacity=.95,
            line=dict(color="#fff4c2", width=1.4)),
            name="فعال‌سازی گسترده شبکه", hoverinfo="skip"))

    # A shock wave is represented as a clear, lightweight luminous activation state.
    pulse_count = max(8, int(10 + intensity*24)) if shock else 0
    if pulse_count:
        selected_edges = [edges[(k*13) % len(edges)] for k in range(pulse_count)]
        pxs, pys, pzs = [], [], []
        for k, (i, j) in enumerate(selected_edges):
            p, q = nodes[i], nodes[j]
            t = (k / pulse_count) % 1
            point = p*(1-t)+q*t
            pxs.append(point[0]); pys.append(point[1]); pzs.append(point[2])
        fig.add_trace(go.Scatter3d(x=pxs, y=pys, z=pzs, mode="markers",
            marker=dict(size=8, color="#ffffff", opacity=1,
            line=dict(color="#ffb52e", width=3)),
            name="پالس‌های شوک عصبی", hoverinfo="skip"))

    fig.update_layout(
        title=dict(text="NEUROBIO AI  |  3D HUMAN BRAIN • NEURAL ACTIVATION",
                   x=.5, font=dict(size=19, color="#ffe0a3" if intensity>.65 else "#aaffdf")),
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color="#effffb", family="Vazirmatn, Arial, sans-serif"),
        height=760, autosize=True, margin=dict(l=0,r=0,t=75,b=0),
        scene=dict(bgcolor=BG,
            xaxis=dict(visible=False, range=[-1.35,1.35]),
            yaxis=dict(visible=False, range=[-1.55,1.35]),
            zaxis=dict(visible=False, range=[-1.85,1.25]),
            aspectmode="manual", aspectratio=dict(x=1.05,y=1.18,z=1.12),
            camera=dict(eye=dict(x=1.65,y=1.55,z=1.10)),
            dragmode="orbit"),
        legend=dict(orientation="h", y=1.01, x=.5, xanchor="center",
                    font=dict(color="#d9fff2")))
    return fig
