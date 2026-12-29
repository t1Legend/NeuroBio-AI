import numpy as np
import plotly.graph_objects as go


REGIONS = {
    "پیشانی": {"center": (-0.48, 0.34, 0.08), "color": "#ff5b5b"},
    "آهیانه‌ای": {"center": (0.05, 0.48, 0.22), "color": "#ff7777"},
    "گیجگاهی": {"center": (-0.55, -0.22, -0.08), "color": "#ff4545"},
    "پس‌سری": {"center": (0.55, -0.28, 0.02), "color": "#ff8b8b"},
    "لیمبیک": {"center": (0.02, -0.02, -0.12), "color": "#ff3333"},
    "مخچه": {"center": (0.15, -0.65, -0.42), "color": "#e94b63"},
}


def _brain_surface():
    """Create two stylized hemispheric surfaces as an educational 3D shell."""
    traces = []
    u = np.linspace(0, 2 * np.pi, 70)
    v = np.linspace(0, np.pi, 48)
    U, V = np.meshgrid(u, v)

    for side in (-1, 1):
        x = 1.02 * np.sin(V) * np.cos(U)
        y = 1.28 * np.sin(V) * np.sin(U)
        z = 0.88 * np.cos(V)

        fold = 1 + 0.035 * np.sin(9 * U) * np.sin(5 * V) + 0.018 * np.cos(13 * U + 3 * V)
        x *= fold
        y *= fold
        z *= fold
        x = side * (np.abs(x) * 0.98 + 0.035)

        traces.append(go.Surface(
            x=x, y=y, z=z,
            colorscale=[[0, "#581b2b"], [0.45, "#a52b42"], [1, "#e65b70"]],
            cmin=-1, cmax=1, showscale=False, opacity=0.20,
            surfacecolor=np.sin(U * 3) * np.cos(V * 4),
            lighting=dict(ambient=0.55, diffuse=0.75, specular=0.35, roughness=0.8),
            lightposition=dict(x=100, y=150, z=100),
            hoverinfo="skip", name="پوسته شماتیک نیمکره"
        ))
    return traces


def _sample_region_points(rng, count, region_name):
    cx, cy, cz = REGIONS[region_name]["center"]
    points = []
    for _ in range(count):
        for _attempt in range(100):
            p = np.array([cx, cy, cz]) + rng.normal(0, [0.22, 0.24, 0.19])
            envelope = (p[0] / 1.04) ** 2 + (p[1] / 1.31) ** 2 + (p[2] / 0.91) ** 2
            if envelope < 0.88:
                points.append(p)
                break
        else:
            points.append(np.array([cx, cy, cz]))
    return np.asarray(points)


def _make_network(node_count=90, density=0.075, seed=17):
    rng = np.random.default_rng(seed)
    region_names = list(REGIONS)
    counts = np.full(len(region_names), node_count // len(region_names), dtype=int)
    counts[:node_count % len(region_names)] += 1

    xyz, labels, colors = [], [], []
    for name, count in zip(region_names, counts):
        pts = _sample_region_points(rng, int(count), name)
        xyz.extend(pts)
        labels.extend([name] * int(count))
        colors.extend([REGIONS[name]["color"]] * int(count))

    xyz = np.asarray(xyz)
    edges = []
    for i in range(node_count):
        for j in range(i + 1, node_count):
            distance = np.linalg.norm(xyz[i] - xyz[j])
            probability = density * np.exp(-distance / 1.25) + density * 0.10
            if rng.random() < min(probability, 0.45):
                edges.append((i, j, distance))

    if not edges and node_count > 1:
        edges = [
            (i, i + 1, float(np.linalg.norm(xyz[i] - xyz[i + 1])))
            for i in range(node_count - 1)
        ]
    return xyz, labels, colors, edges


def _propagation_tree(xyz, labels, edges, stimulus_region):
    """
    Multi-source propagation from every node in the selected region.
    This is a visual educational simulation, not measured neural conduction.
    """
    n = len(xyz)
    adjacency = [[] for _ in range(n)]
    for i, j, distance in edges:
        delay = 0.45 + float(distance) * 0.55
        adjacency[i].append((j, delay))
        adjacency[j].append((i, delay))

    # Start the electrical activity from ALL nodes in the chosen region,
    # not just one randomly selected node.
    sources = [i for i, region in enumerate(labels) if region == stimulus_region]
    if not sources:
        return [], {}, []

    arrival = {source: 0.0 for source in sources}
    parent = {}
    visited = set()

    while len(visited) < n:
        remaining = [i for i in arrival if i not in visited]
        if not remaining:
            break
        current = min(remaining, key=lambda i: arrival[i])
        visited.add(current)

        for neighbor, delay in adjacency[current]:
            new_time = arrival[current] + delay
            if neighbor not in visited and new_time < arrival.get(neighbor, float("inf")):
                arrival[neighbor] = new_time
                parent[neighbor] = current

    tree_edges = []
    for child, par in parent.items():
        edge_delay = next(
            (d for neighbor, d in adjacency[par] if neighbor == child),
            0.7
        )
        tree_edges.append((par, child, arrival[par], edge_delay))

    return tree_edges, arrival, sources


def _pulse_coordinates(xyz, tree_edges, time_value, trail_length=0.22):
    """Return short luminous trails and bright pulse heads for the current time."""
    trail_x, trail_y, trail_z = [], [], []
    head_x, head_y, head_z = [], [], []

    for parent, child, start_time, delay in tree_edges:
        progress = (time_value - start_time) / delay
        if not (0.0 <= progress <= 1.0):
            continue

        a = xyz[parent]
        b = xyz[child]
        head = a + (b - a) * progress
        tail_progress = max(0.0, progress - trail_length / max(delay, 0.001))
        tail = a + (b - a) * tail_progress

        # Each pulse has a short glowing tail behind its bright head.
        trail_x.extend([tail[0], head[0], None])
        trail_y.extend([tail[1], head[1], None])
        trail_z.extend([tail[2], head[2], None])
        head_x.append(head[0])
        head_y.append(head[1])
        head_z.append(head[2])

    return trail_x, trail_y, trail_z, head_x, head_y, head_z


def create_connectome_figure(
    node_count=90,
    density=0.075,
    selected_region="همه نواحی",
    stimulus_region="پیشانی",
    stimulation=False,
    seed=17,
):
    """Build a 3D brain/connectome with traveling electrical pulses."""
    xyz, labels, colors, edges = _make_network(node_count, density, seed)
    fig = go.Figure()

    for surface in _brain_surface():
        fig.add_trace(surface)

    show_mask = np.array([
        selected_region == "همه نواحی" or region == selected_region
        for region in labels
    ])

    # All fibers remain dim; only moving pulse traces show signal propagation.
    edge_x, edge_y, edge_z = [], [], []
    for i, j, _distance in edges:
        if show_mask[i] or show_mask[j]:
            edge_x.extend([xyz[i, 0], xyz[j, 0], None])
            edge_y.extend([xyz[i, 1], xyz[j, 1], None])
            edge_z.extend([xyz[i, 2], xyz[j, 2], None])

    fig.add_trace(go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z, mode="lines",
        line=dict(color="rgba(255,105,125,0.24)", width=2),
        hoverinfo="skip", name="رشته‌های عصبی"
    ))

    shown = np.where(show_mask)[0]
    fig.add_trace(go.Scatter3d(
        x=xyz[shown, 0], y=xyz[shown, 1], z=xyz[shown, 2],
        mode="markers",
        marker=dict(
            size=4.8,
            color=[colors[i] for i in shown],
            opacity=0.96,
            line=dict(color="#fff0f0", width=0.7),
        ),
        text=[f"ناحیه: {labels[i]}<br>گره عصبی: {i + 1}" for i in shown],
        hovertemplate="%{text}<extra></extra>",
        name="گره‌های عصبی"
    ))

    # These two traces are animated: an electric streak and its bright head.
    trail_trace_index = len(fig.data)
    fig.add_trace(go.Scatter3d(
        x=[], y=[], z=[], mode="lines",
        line=dict(color="#00eaff", width=11),
        hoverinfo="skip", name="رد نورانی جریان"
    ))
    head_trace_index = len(fig.data)
    fig.add_trace(go.Scatter3d(
        x=[], y=[], z=[], mode="markers",
        marker=dict(
            size=7,
            color="#ffffff",
            opacity=1,
            line=dict(color="#00eaff", width=7),
        ),
        hoverinfo="skip", name="پالس الکتریکی"
    ))

    source_node = None
    reachable_count = 0

    if stimulation:
        tree_edges, arrival, source_nodes = _propagation_tree(
            xyz, labels, edges, stimulus_region
        )
        reachable_count = len(arrival)

        if tree_edges:
            max_time = max(
                start + delay for _p, _c, start, delay in tree_edges
            )
            frame_count = 64
            times = np.linspace(0, max_time + 0.8, frame_count)

            frames = []
            for frame_number, t in enumerate(times):
                tx, ty, tz, hx, hy, hz = _pulse_coordinates(
                    xyz, tree_edges, float(t)
                )
                frames.append(go.Frame(
                    name=f"pulse_{frame_number}",
                    data=[
                        go.Scatter3d(x=tx, y=ty, z=tz),
                        go.Scatter3d(x=hx, y=hy, z=hz),
                    ],
                    traces=[trail_trace_index, head_trace_index],
                ))

            fig.frames = frames

            # Start with the first animation frame visible.
            first = frames[0].data
            fig.data[trail_trace_index].x = first[0].x
            fig.data[trail_trace_index].y = first[0].y
            fig.data[trail_trace_index].z = first[0].z
            fig.data[head_trace_index].x = first[1].x
            fig.data[head_trace_index].y = first[1].y
            fig.data[head_trace_index].z = first[1].z

            fig.update_layout(
                updatemenus=[dict(
                    type="buttons",
                    showactive=False,
                    x=0.5, y=1.02,
                    xanchor="center", yanchor="bottom",
                    direction="left",
                    buttons=[
                        dict(
                            label="▶ شروع حرکت جریان",
                            method="animate",
                            args=[
                                None,
                                {
                                    # redraw=False keeps the 3D scene/camera stable
                                    "frame": {"duration": 110, "redraw": True},
                                    "transition": {"duration": 0},
                                    "fromcurrent": True,
                                    "mode": "immediate",
                                },
                            ],
                        ),
                        dict(
                            label="Ⅱ توقف",
                            method="animate",
                            args=[
                                [None],
                                {
                                    "frame": {"duration": 0, "redraw": False},
                                    "transition": {"duration": 0},
                                    "mode": "immediate",
                                },
                            ],
                        ),
                    ],
                )],
            )

    # Region labels
    if selected_region == "همه نواحی":
        for name, info in REGIONS.items():
            cx, cy, cz = info["center"]
            fig.add_trace(go.Scatter3d(
                x=[cx], y=[cy], z=[cz + 0.22], mode="text",
                text=[name], textfont=dict(size=10, color="#ffe4e8"),
                hoverinfo="skip", showlegend=False
            ))

    fig.update_layout(
        template="plotly_dark",
        height=760,
        autosize=True,
        paper_bgcolor="#080d12",
        plot_bgcolor="#080d12",
        font=dict(family="Vazirmatn, Arial", color="#f5f5f5"),
        title=dict(
            text=(
                "BRAIN CONNECTOME | جریان الکتریکی در شبکه عصبی"
                if stimulation else
                "BRAIN CONNECTOME | نقشه سه‌بعدی اتصالات مغز"
            ),
            x=0.5
        ),
        margin=dict(l=0, r=0, t=75, b=0),
        legend=dict(
            orientation="h", yanchor="bottom", y=0.01,
            xanchor="center", x=0.5,
            bgcolor="rgba(8,13,18,0.55)"
        ),
        # Keep the user's zoom, pan and rotation while animation frames update.
        uirevision="brain-connectome-camera",
        scene=dict(
            uirevision="brain-connectome-camera",
            xaxis=dict(visible=False, range=[-1.35, 1.35]),
            yaxis=dict(visible=False, range=[-1.5, 1.5]),
            zaxis=dict(visible=False, range=[-1.15, 1.15]),
            aspectmode="data",
            camera=dict(eye=dict(x=1.65, y=1.65, z=1.05)),
            bgcolor="#080d12",
        ),
    )

    active_nodes = set()
    if stimulation:
        _tree, arrival, _sources = _propagation_tree(
            xyz, labels, edges, stimulus_region
        )
        active_nodes = set(arrival)
        # Keep the original five-value return shape for compatibility.
    return fig, xyz, labels, edges, active_nodes


def render_connectome_lab():
    """Streamlit page for the Brain Connectome laboratory."""
    import streamlit as st

    st.subheader("آزمایشگاه Brain Connectome")
    st.markdown(
        """
        <div class="section-card">
            <h3 style="color:#ff7185 !important;">جریان الکتریکی در شبکه عصبی</h3>
            <p>با روشن‌کردن تحریک، پالس نورانی از ناحیه انتخاب‌شده شروع می‌شود
            و به‌صورت مرحله‌ای در امتداد رشته‌های اتصال حرکت می‌کند؛
            رنگ پایه نورون‌ها ثابت می‌ماند.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        node_count = st.slider(
            "تعداد گره‌های عصبی", 30, 180, 90, 10,
            key="connectome_nodes"
        )
    with c2:
        density = st.slider(
            "تراکم اتصالات", 0.02, 0.20, 0.075, 0.005,
            key="connectome_density"
        )
    with c3:
        selected_region = st.selectbox(
            "فیلتر ناحیه مغز",
            ["همه نواحی"] + list(REGIONS.keys()),
            key="connectome_region",
        )

    c4, c5 = st.columns([2, 1])
    with c4:
        stimulus_region = st.selectbox(
            "ناحیه شروع تحریک",
            list(REGIONS.keys()),
            key="connectome_stim_region",
        )
    with c5:
        stimulation = st.toggle(
            "⚡ فعال‌سازی تحریک",
            value=False,
            key="connectome_stimulation"
        )

    fig, xyz, labels, edges, active_nodes = create_connectome_figure(
        node_count=node_count,
        density=density,
        selected_region=selected_region,
        stimulus_region=stimulus_region,
        stimulation=stimulation,
    )
    reachable_count = len(active_nodes)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "responsive": True,
        },
    )

    if stimulation:
        st.caption(
            "برای حرکت جریان، دکمه «▶ شروع حرکت جریان» را داخل نمودار بزن. "
            "پالس‌ها در طول مسیرهای متصل حرکت می‌کنند؛ همه نورون‌ها یک‌باره تغییر رنگ نمی‌دهند."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("گره‌های عصبی", len(xyz))
    m2.metric("اتصالات شبکه", len(edges))
    m3.metric(
        "تراکم واقعی شبکه",
        f"{(2 * len(edges) / (len(xyz) * (len(xyz) - 1))):.3f}"
    )
    m4.metric(
        "گره‌های قابل‌دسترسی از مبدأ",
        reachable_count if stimulation else 0
    )

    st.markdown("### راهنمای نواحی")
    region_cols = st.columns(3)
    for col, name in zip(region_cols, REGIONS):
        with col:
            st.markdown(f"**{name}**")
            st.caption(f"تعداد گره‌ها: {labels.count(name)}")

    st.info(
        "این نسخه یک شبیه‌سازی سه‌بعدی مفهومی است. شبکه و مسیرهای انتقال به‌صورت "
        "مصنوعی ساخته می‌شوند و داده واقعی MRI، DTI یا کانکتوم انسانی نیستند."
    )
