import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Educational X-ray style model. Anatomy is schematic, not diagnostic.
BG = "#02070D"
XRAY = "#62CFFF"
XRAY_BRIGHT = "#B9F1FF"
NERVE = "#F6D66B"
CYAN = "#35D7FF"
PINK = "#FF6D9C"


def _line(fig, points, color=XRAY, width=3, name=None, opacity=0.9):
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return
    fig.add_trace(go.Scatter3d(
        x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines",
        line=dict(color=color, width=width), opacity=opacity,
        name=name or "", showlegend=bool(name), hoverinfo="skip"
    ))


def _ellipsoid_wire(fig, center, radii, color=XRAY, opacity=.7,
                    latitudes=7, meridians=4, width=2):
    cx, cy, cz = center
    rx, ry, rz = radii
    for phi in np.linspace(-1.15, 1.15, latitudes):
        t = np.linspace(0, 2*np.pi, 40)
        pts = np.column_stack((
            cx + rx*np.cos(phi)*np.cos(t),
            cy + ry*np.cos(phi)*np.sin(t),
            cz + rz*np.sin(phi)*np.ones_like(t)
        ))
        _line(fig, pts, color, width, opacity=opacity)
    for theta in np.linspace(0, 2*np.pi, meridians, endpoint=False):
        phi = np.linspace(-np.pi/2, np.pi/2, 36)
        pts = np.column_stack((
            cx + rx*np.cos(phi)*np.cos(theta),
            cy + ry*np.cos(phi)*np.sin(theta),
            cz + rz*np.sin(phi)
        ))
        _line(fig, pts, color, max(1, width-0.5), opacity=opacity*.8)


def _volume(fig, center, radii, color="#4BAFD8", opacity=.105,
            lat_steps=12, lon_steps=18, name=""):
    cx, cy, cz = center
    rx, ry, rz = radii
    lat = np.linspace(-np.pi/2, np.pi/2, lat_steps+1)
    lon = np.linspace(0, 2*np.pi, lon_steps, endpoint=False)
    LON, LAT = np.meshgrid(lon, lat)
    x = cx + rx*np.cos(LAT)*np.cos(LON)
    y = cy + ry*np.cos(LAT)*np.sin(LON)
    z = cz + rz*np.sin(LAT)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ii, jj, kk = [], [], []
    for row in range(lat_steps):
        for col in range(lon_steps):
            a = row*lon_steps + col
            b = row*lon_steps + (col+1) % lon_steps
            c = (row+1)*lon_steps + col
            d = (row+1)*lon_steps + (col+1) % lon_steps
            ii.extend((a, b))
            jj.extend((c, c))
            kk.extend((d, d))
    fig.add_trace(go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=ii, j=jj, k=kk, color=color, opacity=opacity,
        name=name, showlegend=False, hoverinfo="skip",
        flatshading=False,
        lighting=dict(ambient=.48, diffuse=.8, specular=.5,
                      roughness=.42, fresnel=.2),
        lightposition=dict(x=120, y=180, z=240)
    ))


def _body_volumes(fig):
    # Main torso volumes, with slightly stronger opacity to reveal depth.
    parts = [
        ((0, .02, 7.38), (.30, .25, .39), "سر"),
        ((0, .02, 6.88), (.16, .17, .28), "گردن"),
        ((0, .04, 5.94), (.68, .42, .88), "قفسه سینه"),
        ((0, .04, 5.05), (.48, .36, .54), "شکم"),
        ((0, .04, 4.47), (.49, .38, .32), "لگن"),
    ]
    for center, radii, label in parts:
        _volume(fig, center, radii, opacity=.115, name=label)
    for s in (-1, 1):
        limb_parts = [
            ((s*.66, .02, 6.43), (.30, .30, .31), "شانه"),
            ((s*.91, .02, 5.98), (.22, .23, .55), "بازو"),
            ((s*1.04, .02, 5.40), (.18, .19, .19), "آرنج"),
            ((s*1.10, .02, 4.98), (.16, .18, .46), "ساعد"),
            ((s*.30, .03, 3.91), (.26, .30, .70), "ران"),
            ((s*.31, .03, 3.00), (.20, .23, .22), "زانو"),
            ((s*.32, .03, 2.40), (.18, .22, .60), "ساق"),
            ((s*.32, -.15, 1.80), (.17, .38, .18), "پا"),
        ]
        for center, radii, label in limb_parts:
            _volume(fig, center, radii, opacity=.105,
                    lat_steps=9, lon_steps=14, name=label)


def _body_outline(fig):
    _ellipsoid_wire(fig, (0, 0, 7.38), (.30, .22, .40),
                    XRAY_BRIGHT, .72, 7, 6, 2)
    _line(fig, [(-.12, 0, 7.02), (-.13, 0, 6.86), (0, 0, 6.78),
                (.13, 0, 6.86), (.12, 0, 7.02)], XRAY, 2)
    left = [(-.12, 0, 6.78), (-.35, 0, 6.70), (-.65, 0, 6.57),
            (-.82, 0, 6.34), (-.72, 0, 6.08), (-.60, 0, 5.80),
            (-.52, 0, 5.48), (-.48, 0, 5.12), (-.43, 0, 4.78),
            (-.36, 0, 4.48)]
    right = [(-x, y, z) for x, y, z in left]
    _line(fig, left, XRAY, 3, opacity=.8)
    _line(fig, right, XRAY, 3, opacity=.8)
    _line(fig, [(-.43, 0, 4.78), (-.55, 0, 4.57), (-.54, 0, 4.34),
                (-.38, 0, 4.18), (0, 0, 4.10), (.38, 0, 4.18),
                (.54, 0, 4.34), (.55, 0, 4.57), (.43, 0, 4.78)],
          XRAY, 3, opacity=.8)
    for s in (-1, 1):
        _line(fig, [(s*.65, 0, 6.55), (s*.83, 0, 6.20),
                    (s*.98, 0, 5.82), (s*1.10, 0, 5.43),
                    (s*1.19, 0, 5.02), (s*1.26, 0, 4.64)],
              XRAY, 3, opacity=.78)
        for j in range(4):
            x = s*(1.25 + .035*(j-1.5))
            _line(fig, [(s*1.26, 0, 4.64), (x, -.01, 4.48),
                        (x+s*.025, -.01, 4.34)], XRAY, 1.5, opacity=.7)
        _line(fig, [(s*.27, 0, 4.20), (s*.31, 0, 3.82),
                    (s*.34, 0, 3.42), (s*.34, 0, 3.04),
                    (s*.34, 0, 2.64), (s*.34, 0, 2.25),
                    (s*.34, -.04, 1.88), (s*.34, -.18, 1.62)],
              XRAY, 3, opacity=.8)
        _line(fig, [(s*.48, 0, 4.22), (s*.49, 0, 3.84),
                    (s*.47, 0, 3.45), (s*.44, 0, 3.05),
                    (s*.42, 0, 2.65), (s*.40, 0, 2.25),
                    (s*.39, -.04, 1.88), (s*.40, -.18, 1.62)],
              XRAY, 3, opacity=.8)
        _line(fig, [(s*.34, -.18, 1.62), (s*.34, -.35, 1.55),
                    (s*.34, -.52, 1.55), (s*.34, -.60, 1.60)],
              XRAY, 2, opacity=.75)


def _skeleton(fig):
    _ellipsoid_wire(fig, (0, -.015, 7.39), (.235, .15, .31),
                    XRAY_BRIGHT, .95, 6, 6, 2.2)
    _line(fig, [(-.15, -.02, 7.18), (-.10, -.02, 7.08),
                (0, -.02, 7.04), (.10, -.02, 7.08),
                (.15, -.02, 7.18)], XRAY_BRIGHT, 2)
    for s in (-1, 1):
        _ellipsoid_wire(fig, (s*.09, -.17, 7.43), (.055, .025, .065),
                        XRAY, .8, 3, 3, 1.4)
    spine_z = np.linspace(6.88, 4.30, 18)
    for z in spine_z:
        r = .055 if z > 5 else .07
        _ellipsoid_wire(fig, (0, -.04, z), (r, .045, .055),
                        XRAY_BRIGHT, .95, 2, 3, 1.4)
    _line(fig, [(0, -.04, 6.98), (0, -.04, 4.24)],
          XRAY_BRIGHT, 2, "ستون مهره‌ها")
    for z, width in zip(np.linspace(6.45, 5.35, 7), np.linspace(.30, .52, 7)):
        t = np.linspace(0, np.pi, 22)
        _line(fig, np.column_stack((width*np.cos(t),
                                    -.11-.025*np.sin(t),
                                    z-.13*np.sin(t))), XRAY, 1.7, opacity=.8)
    _line(fig, [(-.42, -.03, 4.48), (-.35, -.10, 4.27),
                (-.18, -.13, 4.18), (0, -.14, 4.12),
                (.18, -.13, 4.18), (.35, -.10, 4.27),
                (.42, -.03, 4.48)], XRAY_BRIGHT, 2)
    for s in (-1, 1):
        _line(fig, [(s*.70, -.04, 6.45), (s*.94, -.05, 5.80),
                    (s*1.04, -.05, 5.43)], XRAY_BRIGHT, 3)
        _line(fig, [(s*.99, -.04, 5.40), (s*1.14, -.05, 4.82)],
              XRAY_BRIGHT, 2.5)
        _line(fig, [(s*.28, -.05, 4.25), (s*.34, -.06, 3.05)],
              XRAY_BRIGHT, 4)
        _line(fig, [(s*.34, -.06, 3.02), (s*.34, -.06, 1.90)],
              XRAY_BRIGHT, 3)
        _ellipsoid_wire(fig, (s*.34, -.10, 3.03), (.09, .035, .10),
                        XRAY_BRIGHT, .9, 2, 3, 1.4)


def _brain_and_nerves(fig):
    for s in (-1, 1):
        _ellipsoid_wire(fig, (s*.115, -.04, 7.48), (.16, .13, .20),
                        "#8ADFFF", .98, 6, 5, 2)
        for z in [7.38, 7.44, 7.50, 7.56]:
            _line(fig, [(s*.03, -.17, z), (s*.10, -.18, z+.025),
                        (s*.18, -.15, z), (s*.23, -.08, z-.015)],
                  "#9DEBFF", 1.5, opacity=.9)
    _ellipsoid_wire(fig, (0, -.10, 7.25), (.13, .10, .10),
                    "#86D9FF", .9, 4, 4, 1.5)
    z = np.linspace(6.95, 4.32, 25)
    _line(fig, [(0, -.205, zz) for zz in z], PINK, 5, "نخاع شوکی", .98)
    for s in (-1, 1):
        leg = [(s*.34, -.59, 1.60), (s*.34, -.48, 1.65),
               (s*.34, -.28, 1.78), (s*.34, -.17, 2.08),
               (s*.34, -.16, 2.48), (s*.34, -.15, 2.90),
               (s*.35, -.15, 3.35), (s*.38, -.15, 3.75),
               (s*.36, -.15, 4.10), (s*.25, -.18, 4.35),
               (s*.12, -.20, 4.48), (0, -.205, 4.55)]
        _line(fig, leg, NERVE, 3.2, "اعصاب سیاتیک و تیبیال", .98)
        arm = [(s*.04, -.18, 6.60), (s*.28, -.18, 6.58),
               (s*.52, -.16, 6.52), (s*.70, -.12, 6.40),
               (s*.85, -.12, 6.12), (s*.98, -.12, 5.78),
               (s*1.08, -.12, 5.42), (s*1.15, -.12, 5.00),
               (s*1.25, -.12, 4.60)]
        _line(fig, arm, "#7DEBD0", 2.8, "شبکه عصبی بازویی", .95)
        for j in (-1, 0, 1):
            _line(fig, [(s*1.25, -.12, 4.60),
                        (s*(1.25+.045*j), -.14, 4.47),
                        (s*(1.25+.07*j), -.14, 4.34)],
                  "#7DEBD0", 1.4, opacity=.85)
        for zz in [6.45, 6.10, 5.78, 5.45, 5.10, 4.78]:
            _line(fig, [(0, -.20, zz), (s*.17, -.19, zz-.04),
                        (s*.30, -.16, zz-.10)], "#9BE8FF", 1.5, opacity=.8)


def _labels(fig):
    labels = [
        (0, -.30, 7.77, "مغز"), (0, -.29, 7.17, "ساقه مغز"),
        (0, -.30, 6.45, "نخاع شوکی"), (-.68, -.02, 6.53, "شانه"),
        (.72, -.02, 5.95, "بازو"), (-.57, -.02, 5.55, "قفسه سینه"),
        (.56, -.02, 4.92, "شکم"), (0, -.26, 4.20, "لگن"),
        (-.58, -.02, 3.45, "ران"), (.55, -.02, 2.55, "ساق پا"),
        (0, -.62, 1.43, "کف پا")
    ]
    x, y, z, txt = zip(*labels)
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z, mode="text", text=txt,
        textfont=dict(size=11, color="#C9F3FF"),
        textposition="middle center", showlegend=False, hoverinfo="skip"
    ))


def _sample_route(route, count=42):
    p = np.asarray(route, dtype=float)
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(d)]
    target = np.linspace(0, cumulative[-1], count)
    return np.column_stack([
        np.interp(target, cumulative, p[:, axis]) for axis in range(3)
    ])


def _animate(fig, route, stimulus):
    points = _sample_route(route, 42)
    # The pulse trace is explicitly passed; no fragile "last trace" indexing.
    pulse_trace = len(fig.data) - 1
    frames = []
    for i, point in enumerate(points):
        trail = points[max(0, i-4):i+1]
        frames.append(go.Frame(
            name=str(i),
            data=[go.Scatter3d(
                x=trail[:, 0], y=trail[:, 1], z=trail[:, 2],
                mode="lines+markers",
                line=dict(color=CYAN, width=5),
                marker=dict(
                    size=[3]*(len(trail)-1)+[8],
                    color=["#1686A8"]*(len(trail)-1)+["#FFFFFF"],
                    line=dict(color=CYAN, width=2)
                ),
                showlegend=False, hoverinfo="skip"
            )],
            traces=[pulse_trace]
        ))
    fig.frames = frames
    frame_ms = int(np.interp(stimulus, [1, 100], [85, 38]))
    fig.update_layout(updatemenus=[dict(
        type="buttons", direction="left", showactive=False,
        x=.02, y=1.10, xanchor="left", yanchor="top",
        buttons=[
            dict(label="▶ شروع حرکت پیام عصبی", method="animate",
                 args=[None, dict(
                     # redraw=False is important: it avoids rebuilding the
                     # 3D scene on every frame and helps preserve user zoom.
                     frame=dict(duration=frame_ms, redraw=False),
                     transition=dict(duration=0), fromcurrent=True,
                     mode="immediate"
                 )]),
            dict(label="Ⅱ توقف", method="animate",
                 args=[[None], dict(
                     frame=dict(duration=0, redraw=False),
                     transition=dict(duration=0), mode="immediate"
                 )])
        ]
    )])


def create_human_nervous_system(stimulus=70, animate=True,
                                pathway="کف پای چپ تا مغز"):
    fig = go.Figure()
    _body_volumes(fig)
    _body_outline(fig)
    _skeleton(fig)
    _brain_and_nerves(fig)
    _labels(fig)

    side = 1 if pathway == "کف پای راست تا مغز" else -1
    route = [
        (side*.34, -.59, 1.60), (side*.34, -.48, 1.65),
        (side*.34, -.28, 1.78), (side*.34, -.17, 2.08),
        (side*.34, -.16, 2.48), (side*.34, -.15, 2.90),
        (side*.35, -.15, 3.35), (side*.38, -.15, 3.75),
        (side*.36, -.15, 4.10), (side*.25, -.18, 4.35),
        (side*.12, -.20, 4.48), (0, -.205, 4.55),
        (0, -.205, 4.90), (0, -.205, 5.35),
        (0, -.205, 5.80), (0, -.205, 6.25),
        (0, -.205, 6.65), (0, -.16, 6.95),
        (0, -.12, 7.18), (0, -.08, 7.42)
    ]
    start = route[0]
    fig.add_trace(go.Scatter3d(
        x=[start[0]], y=[start[1]], z=[start[2]],
        mode="markers+text",
        marker=dict(size=7, color="#FF9F43",
                    line=dict(color="white", width=2)),
        text=["تحریک"], textposition="bottom center",
        textfont=dict(color="#FFE2B8", size=10),
        name="محل تحریک", showlegend=True
    ))
    if animate:
        fig.add_trace(go.Scatter3d(
            x=[start[0]], y=[start[1]], z=[start[2]],
            mode="lines+markers", line=dict(color=CYAN, width=5),
            marker=dict(size=8, color="white",
                        line=dict(color=CYAN, width=2)),
            showlegend=False, hoverinfo="skip"
        ))
        _animate(fig, route, int(stimulus))

    fig.update_layout(
        title=dict(text="سیستم عصبی انسان | نمای شفاف سه‌بعدی",
                   x=.5, font=dict(size=18, color="#DDF7FF")),
        height=850, template="plotly_dark",
        paper_bgcolor=BG, plot_bgcolor=BG,
        margin=dict(l=0, r=0, t=105, b=0),
        uirevision="human-nervous-system-xray-v2",
        scene=dict(
            bgcolor=BG,
            xaxis=dict(visible=False, range=[-1.55, 1.55]),
            yaxis=dict(visible=False, range=[-1.05, 1.05]),
            zaxis=dict(visible=False, range=[1.30, 7.95]),
            aspectmode="manual",
            aspectratio=dict(x=.88, y=.82, z=1.55),
            camera=dict(eye=dict(x=1.65, y=2.15, z=.55),
                        up=dict(x=0, y=0, z=1)),
            dragmode="orbit",
            uirevision="keep-camera-during-pulse"
        ),
        legend=dict(orientation="h", y=-.02, x=.02,
                    bgcolor="rgba(0,0,0,0)")
    )
    return fig


def render_human_nervous_system_lab():
    st.subheader("آزمایشگاه سه‌بعدی سیستم عصبی انسان")
    st.markdown(
        "مدل شفاف سه‌بعدی را با ماوس بچرخان و با چرخ ماوس زوم کن؛ "
        "هنگام حرکت پیام عصبی نیز می‌توانی زوم و چرخش را ادامه بدهی."
    )
    left, right = st.columns(2)
    with left:
        pathway = st.selectbox(
            "مسیر پیام عصبی",
            ["کف پای چپ تا مغز", "کف پای راست تا مغز"],
            key="human_nervous_pathway"
        )
    with right:
        stimulus = st.slider(
            "شدت تحریک", 1, 100, 70,
            key="human_nervous_stimulus"
        )
    a, b, c = st.columns(3)
    a.metric("شدت تحریک", f"{stimulus}%")
    b.metric("مبدأ پیام", "کف پا")
    c.metric("مقصد پیام", "مغز")

    fig = create_human_nervous_system(stimulus, True, pathway)
    st.plotly_chart(
        fig, use_container_width=True,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "displayModeBar": True,
            "responsive": True,
            "doubleClick": "reset"
        },
        key="human_nervous_system_3d_chart"
    )
    st.caption(
        "برچسب‌ها: مغز، ساقه مغز، نخاع، شانه، بازو، قفسه سینه، شکم، لگن، ران، ساق پا و کف پا"
    )
    st.info(
        "این مدل تصویرسازی آموزشی شماتیک با ظاهر شفاف شبیه اشعه ایکس است؛ "
        "برای تشخیص پزشکی یا نمایش دقیق آناتومی فردی طراحی نشده است."
    )
