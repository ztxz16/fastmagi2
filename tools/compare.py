"""Approximate denoiser FLOPs for MAGI-2 and MiniMax H3-Base.

Both models attend to the joint text/audio/video sequence. One multiply-add
counts as two operations. Omit time modulation, conditioning/refiners, routing,
normalization, elementwise kernels, encoders, VAEs, communication and padding.
"""
from math import ceil


def estimate(rows, params, heads_width, depth, passes):
    linear = 2 * rows * params
    attention = 4 * rows * rows * heads_width * depth
    return passes * (linear + attention) / 1e15


def h3(frames, width, height, text):
    assert frames % 17 == 5 and width % 32 == height % 32 == 0
    rows = ((frames - 5) // 17 * 5 + 2) * (width // 32) * (height // 32)
    rows += round(frames * 40 / 24) * 2 + text
    params = 50 * 5376 * (4 * 7168 + 3 * 14336)
    return rows, estimate(rows, params, 7168, 50, 49)


def magi(frames, width, height, text):
    assert frames % 4 == 2 and width % 16 == height % 16 == 0
    rows = ((frames - 2) // 4 + 1) * (width // 16) * (height // 16)
    rows += ceil(frames / 25 * 44100 / 1024) + text
    attention = 40 * 6144 * (10240 + 8192)
    dense = 4 * 3 * 6144 * 16384
    split_merge = 2 * 6144 * 8192
    shared_and_modality = 2 * 3 * 6144 * 2048
    selected = 16 * 8 * 3 * 512 * 2048
    params = attention + dense + 36 * (split_merge + shared_and_modality + selected)
    return rows, estimate(rows, params, 8192, 40, 16)


if __name__ == "__main__":
    for hf, mf in [(124, 130), (243, 250)]:
        h, ph = h3(hf, 1280, 704, 64)
        m, pm = magi(mf, 1280, 704, 64)
        print(f"H3 {hf/24:.2f}s {h} rows {ph:.2f} PFLOP, "
              f"MAGI {mf/25:.2f}s {m} rows {pm:.2f} PFLOP, ratio {pm/ph:.3f}")
