import numpy as np
import plotly.graph_objects as go
import streamlit as st


BG = "#080d16"
RED = "#ff303f"
RED_LIGHT = "#ff777f"
CYAN = "#42e6d0"
GOLD = "#ffd45a"
PURPLE = "#b58cff"


def _sphere(center, radii, resolution=22):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    U, V = np.meshgrid(u, v)
    x = center[0] + radii[0] * np.cos(U) * np.sin(V)
    y = center[1] + radii[1] * np.sin(U) * np.sin(V)
    z = center[2] + radii[2] * np.cos(V)
    return x, y, z


def _tube_points(points, radius=0.025, sides=8):
    """Create a lightweight tube mesh around a 3D polyline."""
    p = np.asarray(points, dtype=float)
    verts, faces = [], []
    for i, point in enumerate(p):
        tangent = p[min(i + 1, len(p)-1)] - p[max(i - 1, 0)]
        norm = np.linalg.norm(tangent)
        tangent = tangent / norm if norm else np.array([1., 0., 0.])
        helper = np.array([0., 0., 1.]) if abs(tangent[2]) < .9 else np.array([0., 1., 0.])
        n1 = np.cross(tangent, helper)
        n1 /= max(np.linalg.norm(n1), 1e-9)
        n2 = np.cross(tangent, n1)
        for j in range(sides):
            a = 2 * np.pi * j / sides
            v = point + radius * (np.cos(a) * n1 + np.sin(a) * n2)
            verts.append(v)
    for i in range(len(p)-1):
        for j in range(sides):
            a = i*sides+j
            b = i*sides+(j+1)%sides
            c = (i+1)*sides+(j+1)%sides
            d = (i+1)*sides+j
            faces.extend([[a,b,c],[a,c,d]])
    v = np.asarray(verts)
    f = np.asarray(faces)
    return v[:,0], v[:,1], v[:,2], f[:,0], f[:,1], f[:,2]


def _add_tube(fig, points, color=RED_LIGHT, radius=.018, name=None, opacity=1):
    x,y,z,i,j,k = _tube_points(points, radius)
    fig.add_trace(go.Mesh3d(x=x,y=y,z=z,i=i,j=j,k=k,color=color,
                            opacity=opacity, name=name, showscale=False,
                            hoverinfo="skip", lighting=dict(ambient=.45,diffuse=.8,
                            specular=.65,roughness=.35)))


def _add_soma(fig):
    x,y,z = _sphere((0,0,0),(.34,.34,.34),30)
    fig.add_trace(go.Surface(x=x,y=y,z=z,colorscale=[[0,"#74121d"],[.45,"#d91f36"],[1,"#ff9a9e"]],
                              showscale=False, name="جسم سلولی", hoverinfo="skip",
                              lighting=dict(ambient=.5,diffuse=.8,specular=.7,roughness=.35)))
    x,y,z = _sphere((-.04,.02,.03),(.13,.13,.13),20)
    fig.add_trace(go.Surface(x=x,y=y,z=z,colorscale=[[0,"#40165f"],[1,"#d4a5ff"]],
                              showscale=False,name="هسته",hoverinfo="skip"))
    x,y,z = _sphere((-.01,.04,.10),(.045,.045,.045),14)
    fig.add_trace(go.Surface(x=x,y=y,z=z,colorscale=[[0,"#6b2c86"],[1,"#f4d7ff"]],
                              showscale=False,name="هستک",hoverinfo="skip"))


def _dendrite_paths():
    rng = np.random.default_rng(21)
    paths=[]
    # Eight primary dendrites, each with progressively finer branches.
    for n in range(8):
        angle = 2*np.pi*n/8
        direction=np.array([np.cos(angle),np.sin(angle), .45*np.sin(angle*2)])
        start=np.array([0.,0.,0.])
        end=direction*np.array([.95,.95,.8])
        mid=.48*end + np.array([0,0,.10*np.cos(angle*3)])
        paths.append([start,mid,end])
        for side in (-1,1):
            base=.62*end
            tangent=np.array([-direction[1],direction[0],.25*side])
            tip=base + .42*(.55*direction + side*.85*tangent)
            bend=base + .18*direction + side*.12*tangent
            paths.append([base,bend,tip])
            for branch_side in (-1,1):
                p2=tip + .22*(.5*direction + branch_side*.7*tangent)
                paths.append([tip,.5*(tip+p2)+np.array([0,0,.04]),p2])
    return paths


def _base_neuron(show_labels=True):
    fig=go.Figure()
    _add_soma(fig)
    # Dendrites taper visually using thin tubes, with many branches.
    for idx,path in enumerate(_dendrite_paths()):
        _add_tube(fig,path,color="#ff626d" if idx%3 else "#ff9a9e",
                  radius=.012 if len(path)>2 else .018)
    # Axon hillock and long axon.
    axon=np.column_stack([np.linspace(.20,.38,50),np.linspace(-.05,-2.0,50),
                          np.linspace(-.12,-.30,50)])
    _add_tube(fig,axon,color="#ff384b",radius=.025,name="آکسون")
    # Myelin segments with gaps (Nodes of Ranvier).
    for t in np.linspace(.12,.91,9):
        center=np.array([.20+.18*t,-.05-1.95*t,-.12-.18*t])
        tangent=np.array([.18,-1.95,-.18]); tangent=tangent/np.linalg.norm(tangent)
        a=np.cross(tangent,[0,0,1]); a=a/np.linalg.norm(a)
        b=np.cross(tangent,a)
        theta=np.linspace(0,2*np.pi,24)
        ring=center + .075*(np.cos(theta)[:,None]*a + np.sin(theta)[:,None]*b)
        fig.add_trace(go.Scatter3d(x=ring[:,0],y=ring[:,1],z=ring[:,2],mode="lines",
                                   line=dict(color=CYAN,width=5),showlegend=False,hoverinfo="skip"))
    # Terminal arbor.
    end=axon[-1]
    for ang in np.linspace(0,2*np.pi,5,endpoint=False):
        mid=end+np.array([.16*np.cos(ang),-.12,.12*np.sin(ang)])
        tip=mid+np.array([.13*np.cos(ang),-.12,.13*np.sin(ang)])
        _add_tube(fig,[end,mid,tip],color="#ff6978",radius=.014)
        x,y,z=_sphere(tip,(.055,.055,.055),10)
        fig.add_trace(go.Surface(x=x,y=y,z=z,colorscale=[[0,"#9b142b"],[1,"#ffb0b7"]],
                                 showscale=False,hoverinfo="skip",name="پایانه آکسونی"))
    if show_labels:
        labels=[("جسم سلولی",0,0,.42),("هسته",-.04,.02,.20),
                ("دندریت",-.8,.65,.5),("غلاف میلین",.29,-1.0,-.22),
                ("گره رانویه",.34,-1.18,-.25),("پایانه آکسونی",.4,-2.2,-.3)]
        for text,x,y,z in labels:
            fig.add_trace(go.Scatter3d(x=[x],y=[y],z=[z],mode="text",
                                       text=[text],textfont=dict(color="white",size=10),
                                       showlegend=False,hoverinfo="skip"))
    fig.update_layout(template="plotly_dark",paper_bgcolor=BG,plot_bgcolor=BG,
        height=650,margin=dict(l=0,r=0,t=45,b=0),
        title=dict(text="آزمایشگاه کالبدشناسی سه‌بعدی نورون",x=.5,font=dict(color="#ff9aa3",size=18)),
        scene=dict(bgcolor=BG, xaxis=dict(visible=False),yaxis=dict(visible=False),
                   zaxis=dict(visible=False),aspectmode="data",
                   camera=dict(eye=dict(x=1.65,y=1.55,z=1.15))),
        showlegend=False)
    return fig


def create_neuron():
    """Backward-compatible function used by the existing app.py."""
    return _base_neuron()


def _signal_figure(stimulus):
    fig=_base_neuron(show_labels=False)
    # Bright traveling impulse along the axon; frames animate one moving signal.
    n=32
    frames=[]
    for i in range(n):
        t=i/(n-1)
        x=.20+.18*t; y=-.05-1.95*t; z=-.12-.18*t
        frames.append(go.Frame(data=[go.Scatter3d(
            x=[x],y=[y],z=[z],mode="markers",
            marker=dict(size=12+int(stimulus/20),color=GOLD,
                        line=dict(color="white",width=3),opacity=1))],
            traces=[len(fig.data)],name=str(i)))
    fig.add_trace(go.Scatter3d(x=[.2],y=[-.05],z=[-.12],mode="markers",
        marker=dict(size=15,color=GOLD,line=dict(color="white",width=3)),
        name="پتانسیل عمل",hoverinfo="skip"))
    fig.frames=frames
    fig.update_layout(title=dict(text=f"انتقال پتانسیل عمل • شدت تحریک {stimulus}%",x=.5),
        updatemenus=[dict(type="buttons",direction="left",x=.5,y=.02,xanchor="center",
        buttons=[
            dict(label="▶ شروع",method="animate",args=[None,dict(frame=dict(duration=65,redraw=True),
                 transition=dict(duration=0),fromcurrent=True,mode="immediate")]),
            dict(label="⏸ توقف",method="animate",args=[[None],dict(frame=dict(duration=0,redraw=False),
                 mode="immediate")])])])
    return fig


def _synapse_figure():
    fig=go.Figure()
    # Presynaptic and postsynaptic terminals.
    for center,color in [((0,0,.35),"#c82d48"),((0,0,-.35),"#315eaa")]:
        x,y,z=_sphere(center,(.55,.55,.28),24)
        fig.add_trace(go.Surface(x=x,y=y,z=z,colorscale=[[0,color],[1,"#ffb1b7" if color=="#c82d48" else "#9cc8ff"]],
                                  showscale=False,hoverinfo="skip"))
    rng=np.random.default_rng(7)
    # Vesicles and released neurotransmitter molecules in the synaptic cleft.
    for _ in range(14):
        x,y,z=_sphere((rng.uniform(-.4,.4),rng.uniform(-.4,.4),rng.uniform(.12,.24)),(.045,.045,.045),9)
        fig.add_trace(go.Surface(x=x,y=y,z=z,colorscale=[[0,"#8c54cf"],[1,"#e6c4ff"]],
                                  showscale=False,hoverinfo="skip"))
    for _ in range(28):
        x,y,z=rng.uniform(-.42,.42),rng.uniform(-.42,.42),rng.uniform(-.12,.12)
        fig.add_trace(go.Scatter3d(x=[x],y=[y],z=[z],mode="markers",
            marker=dict(size=5,color=GOLD,line=dict(color="white",width=.5)),
            showlegend=False,hoverinfo="skip"))
    fig.update_layout(template="plotly_dark",paper_bgcolor=BG,plot_bgcolor=BG,height=520,
        margin=dict(l=0,r=0,t=45,b=0),title=dict(text="سیناپس شیمیایی • وزیکول‌ها و ناقل‌های عصبی",x=.5),
        scene=dict(bgcolor=BG,xaxis=dict(visible=False),yaxis=dict(visible=False),
        zaxis=dict(visible=False),aspectmode="data"),showlegend=False)
    return fig


def _membrane_figure():
    fig=go.Figure()
    # Membrane bilayer as two rows of phospholipid heads and tails.
    xs=np.linspace(-2,2,17)
    for z0 in (-.18,.18):
        for x in xs:
            fig.add_trace(go.Scatter3d(x=[x],y=[0],z=[z0],mode="markers",
                marker=dict(size=10,color="#48c9b0",line=dict(color="white",width=1)),
                showlegend=False,hoverinfo="skip"))
            fig.add_trace(go.Scatter3d(x=[x,x+.03],y=[0,0],z=[z0,z0+(.13 if z0<0 else -.13)],
                mode="lines",line=dict(color="#d6b36a",width=4),showlegend=False,hoverinfo="skip"))
    # Sodium and potassium channels.
    for x,color in [(-.75,"#43b7ff"),(.75,"#ff9c45")]:
        fig.add_trace(go.Scatter3d(x=[x,x],y=[0,0],z=[-.42,.42],mode="lines",
            line=dict(color=color,width=13),name="کانال یونی"))
    for i in range(9):
        x=-1.7+i*.42
        fig.add_trace(go.Scatter3d(x=[x],y=[.12],z=[.48],mode="markers",
            marker=dict(size=7,color="#43b7ff"),showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=[x+.12],y=[.12],z=[-.48],mode="markers",
            marker=dict(size=7,color="#ff9c45"),showlegend=False,hoverinfo="skip"))
    fig.update_layout(template="plotly_dark",paper_bgcolor=BG,plot_bgcolor=BG,height=470,
        margin=dict(l=0,r=0,t=45,b=0),title=dict(text="غشای نورون و کانال‌های سدیم و پتاسیم",x=.5),
        scene=dict(bgcolor=BG,xaxis=dict(visible=False),yaxis=dict(visible=False),
        zaxis=dict(visible=False),aspectmode="data"),showlegend=False)
    return fig


def render_neuron_lab():
    """Streamlit UI for the four integrated neuron-lab stations."""
    st.subheader("آزمایشگاه پیشرفته سه‌بعدی نورون")
    tabs=st.tabs(["۱. کالبدشناسی نورون","۲. انتقال پیام عصبی","۳. آزمایشگاه سیناپس","۴. الکتروفیزیولوژی"])
    with tabs[0]:
        st.caption("ساختار آموزشی نورون: جسم سلولی، هسته، دندریت‌های شاخه‌دار، آکسون، میلین، گره‌های رانویه و پایانه‌ها.")
        st.plotly_chart(_base_neuron(),use_container_width=True,
                        config={"scrollZoom":True,"displaylogo":False},key="neuron_anatomy")
    with tabs[1]:
        stimulus=st.slider("شدت تحریک",0,100,70,key="neuron_stimulus")
        st.caption("مدل مفهومی انتشار پتانسیل عمل در طول آکسون؛ نه اندازه‌گیری آزمایشگاهی واقعی.")
        st.plotly_chart(_signal_figure(stimulus),use_container_width=True,
                        config={"scrollZoom":True,"displaylogo":False},key="neuron_signal")
    with tabs[2]:
        st.caption("نمایش شماتیک پایانه پیش‌سیناپسی، وزیکول‌ها، شکاف سیناپسی و مولکول‌های ناقل عصبی.")
        st.plotly_chart(_synapse_figure(),use_container_width=True,
                        config={"scrollZoom":True,"displaylogo":False},key="neuron_synapse")
    with tabs[3]:
        st.caption("نمایش شماتیک دولایه غشا و کانال‌های یونی. نمودار زیر یک منحنی آموزشی پتانسیل عمل است.")
        st.plotly_chart(_membrane_figure(),use_container_width=True,
                        config={"scrollZoom":True,"displaylogo":False},key="neuron_membrane")
        t=np.linspace(0,8,400)
        voltage=-70 + 105*np.exp(-((t-3.0)/.55)**2) - 18*np.exp(-((t-4.5)/.9)**2)
        curve=go.Figure(go.Scatter(x=t,y=voltage,mode="lines",
            line=dict(color="#ff465e",width=5,shape="spline"),
            fill="tozeroy",fillcolor="rgba(255,70,94,.12)",name="ولتاژ غشا"))
        curve.update_layout(template="plotly_dark",paper_bgcolor=BG,plot_bgcolor=BG,
            height=330,margin=dict(l=25,r=20,t=35,b=25),
            title="نمودار مفهومی پتانسیل عمل",xaxis_title="زمان (واحد نسبی)",
            yaxis_title="ولتاژ غشا (mV)")
        st.plotly_chart(curve,use_container_width=True,key="neuron_voltage")
