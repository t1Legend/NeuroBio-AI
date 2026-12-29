
from collections import Counter
import pandas as pd


def analyze_dna_sequence(sequence, motifs=None):

    sequence = "".join(sequence.split()).upper()

    if not sequence:
        raise ValueError("DNA sequence is empty.")

    valid_bases = {"A", "T", "G", "C"}

    invalid_bases = sorted(
        set(sequence) - valid_bases
    )

    if invalid_bases:
        raise ValueError(
            f"Invalid DNA bases: {invalid_bases}"
        )

    counts = Counter(sequence)

    length = len(sequence)

    gc_count = counts["G"] + counts["C"]

    gc_percentage = (
        gc_count / length
    ) * 100

    if motifs is None:
        motifs = ["ATG", "TATA", "CG"]

    motif_results = {}

    for motif in motifs:

        motif = motif.upper()

        if not motif or not set(motif).issubset(valid_bases):
            raise ValueError(f"Invalid motif: {motif}")

        motif_results[motif] = sequence.count(motif)

    results = {
        "Sequence Length": length,
        "A Count": counts["A"],
        "T Count": counts["T"],
        "G Count": counts["G"],
        "C Count": counts["C"],
        "GC Percentage": round(gc_percentage, 2),
        "AT Percentage": round(
            100 - gc_percentage, 2
        ),
        "Motif Counts": motif_results
    }

    return results


def save_dna_analysis(results, output_path):

    rows = [
        {
            "Metric": key,
            "Value": str(value)
        }
        for key, value in results.items()
    ]

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        output_path,
        index=False
    )

    return dataframe
