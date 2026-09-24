#!/usr/bin/env python3
import csv
import math
from collections import defaultdict

INPUT_CSV = "lane_table.csv"
OUTPUT_CSV = "lane_boundary_approx.csv"


def load_waypoints(path):
    by_link = defaultdict(list)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            by_link[row["link_id"]].append(
                {
                    "waypoint_idx": int(row["waypoint_idx"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "road_width": float(row["road_width"]),
                    "ego_lane": row["ego_lane"],
                }
            )
    for link_id in by_link:
        by_link[link_id].sort(key=lambda r: r["waypoint_idx"])
    return by_link


def compute_boundaries(points):
    n = len(points)
    out = []
    for i in range(n):
        if n == 1:
            dx, dy = 1.0, 0.0
        elif i == 0:
            dx = points[1]["x"] - points[0]["x"]
            dy = points[1]["y"] - points[0]["y"]
        elif i == n - 1:
            dx = points[i]["x"] - points[i - 1]["x"]
            dy = points[i]["y"] - points[i - 1]["y"]
        else:
            dx = points[i + 1]["x"] - points[i - 1]["x"]
            dy = points[i + 1]["y"] - points[i - 1]["y"]

        norm = math.hypot(dx, dy)
        if norm < 1e-9:
            perp_x, perp_y = 0.0, 0.0
        else:
            perp_x, perp_y = -dy / norm, dx / norm

        half_w = points[i]["road_width"] / 2.0
        left_x = points[i]["x"] + perp_x * half_w
        left_y = points[i]["y"] + perp_y * half_w
        right_x = points[i]["x"] - perp_x * half_w
        right_y = points[i]["y"] - perp_y * half_w

        out.append(
            {
                "waypoint_idx": points[i]["waypoint_idx"],
                "center_x": points[i]["x"],
                "center_y": points[i]["y"],
                "left_x": left_x,
                "left_y": left_y,
                "right_x": right_x,
                "right_y": right_y,
                "ego_lane": points[i]["ego_lane"],
            }
        )
    return out


def main():
    by_link = load_waypoints(INPUT_CSV)
    rows = []
    for link_id, points in by_link.items():
        boundaries = compute_boundaries(points)
        for b in boundaries:
            b["link_id"] = link_id
            rows.append(b)

    fieldnames = [
        "link_id",
        "waypoint_idx",
        "ego_lane",
        "center_x",
        "center_y",
        "left_x",
        "left_y",
        "right_x",
        "right_y",
    ]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)}개 waypoint 처리 완료 -> {OUTPUT_CSV}")
    print(f"link 개수: {len(by_link)}")


if __name__ == "__main__":
    main()
