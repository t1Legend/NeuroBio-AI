
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go


def create_neural_network(
    neuron_count=30,
    connection_probability=0.12,
    random_seed=42
):
    rng = np.random.default_rng(random_seed)

    graph = nx.erdos_renyi_graph(
        n=neuron_count,
        p=connection_probability,
        seed=random_seed
    )

    positions = nx.spring_layout(
        graph,
        seed=random_seed,
        dim=3
    )

    nodes = np.array([
        positions[i] for i in range(neuron_count)
    ])

    degrees = dict(graph.degree())

    return graph, nodes, degrees


def analyze_neural_network(graph, degrees):

    records = []

    for neuron, degree in degrees.items():
        records.append({
            "Neuron": neuron,
            "Connections": degree,
            "Central Neuron": degree >= 4
        })

    results = pd.DataFrame(records)

    summary = {
        "Neuron Count": graph.number_of_nodes(),
        "Connection Count": graph.number_of_edges(),
        "Average Connections": (
            np.mean(list(degrees.values()))
        ),
        "Network Density": nx.density(graph),
        "Connected Components": nx.number_connected_components(graph)
    }

    return results, summary


def create_neural_network_figure(
    graph,
    nodes,
    degrees
):
    edge_x = []
    edge_y = []
    edge_z = []

    for source, target in graph.edges():

        edge_x.extend([
            nodes[source][0],
            nodes[target][0],
            None
        ])

        edge_y.extend([
            nodes[source][1],
            nodes[target][1],
            None
        ])

        edge_z.extend([
            nodes[source][2],
            nodes[target][2],
            None
        ])

    edges = go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode="lines",
        line=dict(
            color="#20c997",
            width=2
        ),
        hoverinfo="none"
    )

    nodes_trace = go.Scatter3d(
        x=nodes[:, 0],
        y=nodes[:, 1],
        z=nodes[:, 2],
        mode="markers",
        marker=dict(
            size=[
                5 + degrees[i] for i in range(len(nodes))
            ],
            color=[
                degrees[i] for i in range(len(nodes))
            ],
            colorscale="Greens",
            showscale=True,
            colorbar=dict(title="Connections")
        ),
        text=[
            f"Neuron {i}<br>Connections: {degrees[i]}"
            for i in range(len(nodes))
        ],
        hoverinfo="text"
    )

    figure = go.Figure(
        data=[edges, nodes_trace]
    )

    figure.update_layout(
        title="3D Biological Neural Network",
        template="plotly_dark",
        paper_bgcolor="#080d0b",
        plot_bgcolor="#080d0b",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="#080d0b"
        ),
        height=650,
        margin=dict(l=0, r=0, t=50, b=0)
    )

    return figure
