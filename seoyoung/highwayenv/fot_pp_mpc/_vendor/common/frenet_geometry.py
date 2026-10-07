# -*- coding: utf-8 -*-
"""Frenet ↔ Cartesian 변환의 **정본**. 폴리라인 기준선용이다.

## 왜 여기 있는가

`sampling_JYK_rev11_static` 과 `frenet_planner_rev0_static` 이 **같은 함수를 각각
한 벌씩** 갖고 있었다. 2026-08-08 에 한쪽에만 인자를 추가했다가 **벤치 전체가
`TypeError` 로 깨졌다** — `place_obstacles` 는 rev11 쪽을, 죽은 코드는 fot_rev0
쪽을 부른다. 두 모듈은 이제 여기로 위임한다.

**`reference_perimeter` 는 각 모듈에 남겨 둔다** — 이 모듈은 `track_len` 을
인자로 받아 그 의존을 만들지 않는다.

## 기준 heading 의 두 방식

`d ≠ 0` 인 점을 놓을 때 **법선 방향**이 결과를 좌우한다.

| `heading_interp` | 기준 heading | 결과 |
|---|---|---|
| `False` (기본) | 구간 `[i, i+1]` 의 현 방향 — **구간별 상수** | 꼭짓점에서 `d·κ·Δs` 만큼 **불연속** |
| `True` | 꼭짓점 이등분선 사이 선형 보간 | 연속 |

실측 — `Δs` 1.0 m · `d` 3.0 m 에서 불연속 **최대 226 mm**, `d = 0` 에서 **0.2 mm**
(EXPERIMENT_LOG FP-09d). **결함이 `d` 에 정비례한다.**

기본을 끄는 이유는 **과거 수치와의 비교 가능성**이다. 켜면 `d ≠ 0` 장애물의
위치가 옮겨져 `double`·`blocked` 의 기존 결과와 대조할 수 없다.
"""
from __future__ import annotations

import numpy as np

__all__ = ["vertex_heading", "frenet_to_cartesian_on_polyline"]


def vertex_heading(rx, ry, i: int) -> float:
    """꼭짓점 `i` 의 heading. **인접 두 구간의 이등분선**이다.

    구간 heading 은 꼭짓점에서 `Δφ = κ·Δs` 만큼 계단으로 뛴다. 이등분선을 쓰면
    꼭짓점에서 값이 하나로 정해지므로 그 계단이 없어진다.

    닫힌 폴리라인을 가정해 인덱스를 감는다.
    """
    n = len(rx)
    a, b = (i - 1) % n, (i + 1) % n
    ux, uy = rx[i] - rx[a], ry[i] - ry[a]
    vx, vy = rx[b] - rx[i], ry[b] - ry[i]
    lu = np.hypot(ux, uy) + 1e-12
    lv = np.hypot(vx, vy) + 1e-12
    return float(np.arctan2(uy / lu + vy / lv, ux / lu + vx / lv))


def frenet_to_cartesian_on_polyline(s, d, rx, ry, rs, track_len,
                                    heading_interp: bool = False):
    """Frenet `(s, d)` → `(x, y, ref_heading)`.

    Parameters
    ----------
    s, d : float
        기준선 호장과 부호 있는 횡 오프셋. `s` 는 `track_len` 으로 감는다.
    rx, ry, rs : array
        기준선 폴리라인과 누적 호장.
    track_len : float
        루프 주기. **닫는 현을 포함한 둘레다** (07-1b). 호출부가 계산해 넘긴다.
    heading_interp : bool
        모듈 docstring 참조. 기본은 구 동작이다.
    """
    track_len = float(track_len)
    s = float(s % track_len)

    i = int(np.searchsorted(rs, s) - 1)
    i = int(np.clip(i, 0, len(rs) - 2))

    seg = float(rs[i + 1] - rs[i] + 1e-12)
    t = (s - rs[i]) / seg

    x0 = rx[i] + t * (rx[i + 1] - rx[i])
    y0 = ry[i] + t * (ry[i + 1] - ry[i])
    if heading_interp:
        h0 = vertex_heading(rx, ry, i)
        h1 = vertex_heading(rx, ry, i + 1)
        # 각도 차를 (−π, π] 로 감아서 섞는다. 감지 않으면 ±π 부근에서 한 바퀴 돈다
        dh = (h1 - h0 + np.pi) % (2.0 * np.pi) - np.pi
        ref_hdg = float(h0 + t * dh)
    else:
        ref_hdg = float(np.arctan2(ry[i + 1] - ry[i], rx[i + 1] - rx[i]))

    nx, ny = -np.sin(ref_hdg), np.cos(ref_hdg)
    return float(x0 + d * nx), float(y0 + d * ny), ref_hdg


# 슬라이스 맨 앞에 자차 점을 끼울 때, 첫 세그먼트가 이보다 짧으면 **끼우지 않고
# 첫 점을 옮긴다.** 아주 짧은 세그먼트는 3차 스플라인의 조건수를 나쁘게 만든다.
_MIN_HEAD_SEG_M = 0.1


def slice_local_reference_on_polyline(rx, ry, rs, si, s_window, track_len,
                                      anchor: str = "vertex"):
    """전역 폴리라인에서 국소 슬라이스를 뜬다.

    ``anchor`` — **슬라이스의 `s = 0` 을 어디에 둘 것인가.**

    | 값 | `s = 0` | 결과 |
    |---|---|---|
    | `"vertex"` (기본, 구 동작) | `si` **이상인 첫 레퍼런스 점** | 자차보다 최대 `Δs` 앞이다 |
    | `"ego"` | **자차 station `si` 자체** | 어긋남이 없다 |

    플래너는 `reference.yaw(0.0)` · `curvature(0.0)` 으로 **슬라이스 `s = 0` 을
    자차 위치로 쓴다.** `"vertex"` 에서는 그 지점이 자차보다 앞서 있고, 그 차이가
    자차가 나아감에 따라 **진폭 정확히 `Δs` 인 톱니**로 반복된다 —
    시간 주파수 `v/Δs` (실측 `Δs` 1.0 m 에서 2.89 Hz, 0.5 m 에서 5.93 Hz.
    EXPERIMENT_LOG FP-10c).

    `"ego"` 는 자차 station 에 점을 하나 보간해 맨 앞에 넣는다. 그 점이 원래 첫
    점과 `_MIN_HEAD_SEG_M` 보다 가까우면 **끼우는 대신 첫 점을 그 자리로 옮긴다** —
    어느 쪽이든 `s = 0` 은 정확히 자차다.

    Returns
    -------
    (rx_l, ry_l, rs_l) — 점이 5개 미만이면 `(None, None, None)`
    """
    track_len = float(track_len)
    si = float(si) % track_len
    sj = si + float(s_window)

    if sj <= track_len:
        idx = np.where((rs >= si) & (rs <= sj))[0]
        if len(idx) < 5:
            return None, None, None
        rx_l, ry_l = np.asarray(rx)[idx], np.asarray(ry)[idx]
        rs_l = np.asarray(rs)[idx] - rs[idx][0]
    else:
        idx1 = np.where(rs >= si)[0]
        idx2 = np.where(rs <= (sj - track_len))[0]
        idx = np.concatenate([idx1, idx2])
        if len(idx) < 5:
            return None, None, None
        rx_l, ry_l = np.asarray(rx)[idx], np.asarray(ry)[idx]
        rs_seg = np.asarray(rs)[idx].copy()
        if len(idx2) > 0:
            rs_seg[len(idx1):] += track_len
        rs_l = rs_seg - rs_seg[0]

    if str(anchor).lower() != "ego":
        return rx_l, ry_l, rs_l

    x0, y0, _ = frenet_to_cartesian_on_polyline(si, 0.0, rx, ry, rs, track_len)
    gap = float(np.hypot(rx_l[0] - x0, ry_l[0] - y0))
    if gap >= _MIN_HEAD_SEG_M:
        rx_l = np.concatenate([[x0], rx_l])
        ry_l = np.concatenate([[y0], ry_l])
        rs_l = np.concatenate([[0.0], rs_l + gap])
    else:
        # 이미 거의 겹친다 — 첫 점을 자차 자리로 옮긴다
        rx_l = rx_l.copy(); ry_l = ry_l.copy()
        rx_l[0], ry_l[0] = x0, y0
    return rx_l, ry_l, rs_l
