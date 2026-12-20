"""Prove which membranes cannot overflow positively under the challenge bin protocol."""
import numpy as np


def positive_bound(inputs, recurrent, membrane_bits, threshold=256):
    """Upper bound from all positive rows and any signed 8-bit bias.

    The caller must guarantee at most one row for each electrode and each
    firing neuron between consecutive leak updates. A neuron that fires
    resets to zero, and every other membrane after leak is below threshold.
    The negative clamp cannot raise a membrane above its previous value.
    """
    inputs = np.asarray(inputs)
    recurrent = np.asarray(recurrent)
    neurons = inputs.shape[1] if inputs.ndim == 2 else 0
    fallback = np.zeros(neurons, dtype=bool)
    valid = (
        inputs.shape == (96, neurons)
        and recurrent.shape == (neurons, neurons)
        and np.issubdtype(inputs.dtype, np.integer)
        and np.issubdtype(recurrent.dtype, np.integer)
        and 8 < membrane_bits < 31
        and 0 < threshold < (1 << (membrane_bits - 1))
    )
    if not valid or np.any((inputs < -128) | (inputs > 127)) or np.any((recurrent < -128) | (recurrent > 127)):
        return None, fallback

    limit = (1 << (membrane_bits - 1)) - 1
    maximum = (
        (threshold - 1)
        + 127
        + np.maximum(inputs, 0).sum(axis=0, dtype=np.int64)
        + np.maximum(recurrent, 0).sum(axis=0, dtype=np.int64)
    )
    return maximum, maximum <= limit


def config_lines(inputs, recurrent, membrane_bits):
    maximum, safe = positive_bound(inputs, recurrent, membrane_bits)
    mask = sum(int(bit) << index for index, bit in enumerate(safe))
    extent = int(maximum.max()) if maximum is not None and maximum.size else "unavailable"
    return [
        f"// Positive membrane bound {extent}; {int(safe.sum())}/{safe.size} omit the upper clamp.",
        "`define NEAT_V_HI_SAFE " + (f"{safe.size}'h{mask:x}" if safe.size else "1'b0"),
    ]
