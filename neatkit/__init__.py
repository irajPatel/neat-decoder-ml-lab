"""neatkit: the small shared toolkit of the lab, for building NEW decoder models.

    from neatkit import data, metric, features, work, power

data      load the three sessions with the fair splits (prepared / sandbox / trainonly)
metric    the challenge's R² (NeuroBench), per session and mean
features  causal, chip-friendly features (leaky integrators = shift-and-add) and a ridge read-out
work      count what a model would make a chip do per 4 ms bin (weight additions, neuron updates, values sent)
power     a rough power ESTIMATE from those counts, calibrated on our measured chips. Not a simulation.
"""
