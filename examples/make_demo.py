"""生成 18 米的虚拟隧道，仅用于熟悉 V5 操作。所有尺寸均以米为单位。"""
from pathlib import Path

import numpy as np


def make_points():
    rng = np.random.default_rng(5)
    parts = []

    def surface(x, y, z, intensity):
        xyz = np.broadcast_arrays(x, y, z)
        parts.append(np.column_stack([a.ravel() for a in xyz] +
                                     [np.full(xyz[0].size, intensity)]))

    # X 沿隧道，Y 横向，Z 竖直。沿 X 扫掠圆弧，衬砌底部与道床相交。
    x = np.arange(-9, 9, 0.02)[:, None]
    radius, floor = 2.7, -2.37
    end = np.arccos(floor / radius)
    angle = np.linspace(-end, end, 601)
    surface(x, radius * np.sin(angle), radius * np.cos(angle), 55)
    edge = radius * np.sin(end)
    y = np.linspace(-edge, edge, 161)
    sleeper = (np.abs(x % 0.6 - 0.2) < 0.12) & (np.abs(y) < 1.02)
    surface(x, y, floor + 0.05 * sleeper, 38)

    for side in (-1, 1):
        # 双轨的轨头、内侧轨腰和轨底。
        rail = side * 0.75
        surface(x, rail + np.linspace(-0.034, 0.034, 15), -2.1, 95)
        surface(x, rail - side * 0.009, np.linspace(-2.23, -2.15, 15), 90)
        surface(x, rail + np.linspace(-0.067, 0.067, 21), -2.27, 87)

        # 两侧各两条管线和定间距的双层支架。
        arc = np.linspace(-1.36, 1.36, 19)
        for height in (-0.45, -0.2):
            surface(x, side * (2.31 - 0.036 * np.cos(arc)), height + 0.036 * np.sin(arc), 77)
            for station in np.arange(-8.8, 9, 1.5):
                surface(station + np.linspace(-0.016, 0.016, 6)[:, None],
                        side * np.linspace(2.19, 2.63, 46), height - 0.037, 67)

    # 壁挂箱柜的正面与两个侧面。
    z = np.linspace(0.10, 0.56, 45)
    surface(np.linspace(0.03, 0.37, 34)[:, None], 2.45, z, 80)
    for end_x in (0.03, 0.37):
        surface(end_x, np.linspace(2.45, 2.61, 17)[:, None], z, 72)

    points = np.vstack(parts)
    points[:, :3] += rng.normal(0, 0.0007, size=(len(points), 3))
    rng.shuffle(points)
    return points


def main():
    path = Path(__file__).with_name("tunnel.pts")
    try:
        with path.open("x", encoding="ascii", newline="\n") as output:
            points = make_points()
            output.write(f"{len(points)}\n")
            np.savetxt(output, points, fmt="%.4f %.4f %.4f %d")
    except FileExistsError:
        raise SystemExit(f"文件已存在，未覆盖：{path}") from None
    print(f"已生成 {len(points):,} 点：{path}")


if __name__ == "__main__":
    main()
