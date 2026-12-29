
import numpy as np
import pandas as pd
import plotly.express as px


def create_integration_dataset(sample_count=100, seed=42):

    rng = np.random.default_rng(seed)

    gene_expression = rng.uniform(1, 20, sample_count)

    gc_content = rng.uniform(35, 65, sample_count)

    stimulus = rng.uniform(0, 20, sample_count)

    spike_count = np.where(
        stimulus >= 8,
        1,
        0
    )

    maximum_voltage = (
        -65 + stimulus * 5
        + rng.normal(0, 2, sample_count)
    )

    expression_effect = (
        gene_expression * 0.3
        + rng.normal(0, 1, sample_count)
    )

    dataframe = pd.DataFrame({
        "Gene Expression": gene_expression,
        "GC Content": gc_content,
        "Stimulus": stimulus,
        "Spike Count": spike_count,
        "Maximum Voltage": maximum_voltage,
        "Expression Effect": expression_effect
    })

    return dataframe


def calculate_gene_neural_correlation(dataframe):

    correlation = dataframe.corr(
        numeric_only=True
    )

    return correlation


def create_correlation_figure(correlation):

    figure = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdYlGn",
        aspect="auto",
        title="Gene-Neural Feature Correlation"
    )

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080d0b",
        plot_bgcolor="#080d0b"
    )

    return figure
