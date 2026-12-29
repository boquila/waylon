"""Convert per-frame mel powers into normalized, frequency-major dB images."""

import numpy as np


def db_image(g, bands, spec, info):
    def f(value):
        return g.const(np.asarray(value, np.float32))

    def i(value):
        return g.const(np.asarray(value, np.int64))

    def reduce(op, data):
        return g.op(op, data, axes=[1, 2], keepdims=1)

    log_power = g.op("Log", g.op("Max", bands, f(1e-10)))
    db = g.op("Mul", g.op("Div", log_power, f(np.log(10.0))), f(10.0))
    floor = g.op("Sub", reduce("ReduceMax", db), f(100.0))
    clipped = g.op("Max", db, floor)
    # [batch, frames, mel] with one low and two high edge bands removed.
    cropped = g.op("Slice", clipped, i([1]), i([-2]), i([2]))
    low = reduce("ReduceMin", cropped)
    high = reduce("ReduceMax", cropped)
    spread = g.op("Max", g.op("Sub", high, low), f(1e-10))
    image = g.op("Div", g.op("Sub", high, cropped), spread)
    image = g.op("Unsqueeze", g.op("Transpose", image, perm=[0, 2, 1]), i([1]))
    prefix = g.op("Shape", image, start=0, end=2)
    grid = i([spec["audio"]["n_bins"], info["frames"]])
    sizes = g.op("Concat", prefix, grid, axis=0)
    return g.op(
        "Resize", image, "", "", sizes, mode="linear", coordinate_transformation_mode="half_pixel"
    )
