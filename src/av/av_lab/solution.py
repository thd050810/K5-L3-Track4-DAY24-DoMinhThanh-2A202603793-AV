"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    F = np.eye(4)
    F[0, 2] = dt
    F[1, 3] = dt
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    q = sigma_a ** 2
    block = q * np.array([
        [dt ** 4 / 4, dt ** 3 / 2],
        [dt ** 3 / 2, dt ** 2],
    ])
    Q = np.zeros((4, 4))
    for axis in (0, 1):
        indices = [axis, axis + 2]
        Q[np.ix_(indices, indices)] = block
    return Q
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    ex, ey, eyaw, evx, evy = ego
    dx, dy = x4[0] - ex, x4[1] - ey
    dvx, dvy = x4[2] - evx, x4[3] - evy
    r = math.hypot(dx, dy)
    bearing = wrap_angle(math.atan2(dy, dx) - eyaw)
    rr = (dx * dvx + dy * dvy) / max(r, 1e-12)
    return np.array([r, bearing, rr], dtype=float)[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    ex, ey, _, evx, evy = ego
    dx, dy = x4[0] - ex, x4[1] - ey
    dvx, dvy = x4[2] - evx, x4[3] - evy
    r2 = max(dx * dx + dy * dy, 1e-24)
    r = math.sqrt(r2)
    H = np.zeros((m, 4), dtype=float)
    H[0, :2] = [dx / r, dy / r]
    H[1, :2] = [-dy / r2, dx / r2]
    if m == 3:
        dot = dx * dvx + dy * dvy
        H[2] = [dvx / r - dot * dx / r**3,
                dvy / r - dot * dy / r**3, dx / r, dy / r]
    return H
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x, P, z, z_hat = (np.asarray(v, float) for v in (x, P, z, z_hat))
    H, R = np.asarray(H, float), np.asarray(R, float)
    nu = z - z_hat
    if angle_index is not None:
        nu[angle_index] = wrap_angle(nu[angle_index])
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    x_new = x + K @ nu
    I_KH = np.eye(len(x)) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = (P_new + P_new.T) / 2
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu, S = np.asarray(nu, float), np.asarray(S, float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    values = np.asarray(nis, float).reshape(-1)
    values = values[np.isfinite(values)]
    lo = chi2_ppf(alpha / 2, dof)
    hi = chi2_ppf(1 - alpha / 2, dof)
    mean = float(np.mean(values)) if values.size else float("nan")
    return {"mean": mean, "mean_per_dof": mean / dof, "lo": lo, "hi": hi,
            "frac_inside": float(np.mean((values >= lo) & (values <= hi))) if values.size else float("nan"),
            "n": int(values.size)}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, float).reshape(-1)
    e = e[np.isfinite(e)]
    n = len(e)
    e = e - e.mean() if n else e
    denom = float(e @ e)
    rho = np.array([float(e[:-k] @ e[k:] / denom) if denom > 0 and k < n else 0.0
                    for k in range(1, max_lag + 1)])
    bound = 1.96 / math.sqrt(max(n, 1))
    n_outside = int(np.count_nonzero(np.abs(rho) > bound))
    return {"rho": rho, "bound": bound, "n_outside": n_outside,
            "white": n_outside < math.ceil(0.2 * max_lag)}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    cost = np.asarray(cost, float)
    nt, nm = cost.shape
    if nt == 0 or nm == 0:
        return [], list(range(nt)), list(range(nm))
    valid = np.isfinite(cost) & (cost <= gate)
    finite = cost[valid]
    penalty = max(float(np.max(np.abs(finite))) if finite.size else 1.0, abs(float(gate)), 1.0)
    penalty = (penalty + 1.0) * (min(nt, nm) + 1)
    rows, cols = hungarian_numpy(np.where(valid, cost, penalty))
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]
    used_t = {i for i, _ in pairs}
    used_m = {j for _, j in pairs}
    return pairs, [i for i in range(nt) if i not in used_t], [j for j in range(nm) if j not in used_m]
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    taus = np.asarray(np.arange(0.0, 0.6001, 0.05) if taus is None else taus, float)
    scores = []
    for tau in taus:
        values = np.asarray(run(float(tau)), float)
        values = values[np.isfinite(values)]
        scores.append(float(np.mean(values)) if values.size else float("inf"))
    scores = np.asarray(scores)
    best = int(np.argmin(scores))
    tau_hat = float(taus[best])
    if 0 < best < len(taus) - 1 and np.all(np.isfinite(scores[best - 1:best + 2])):
        x = taus[best - 1:best + 2]
        y = scores[best - 1:best + 2]
        a, b, _ = np.polyfit(x, y, 2)
        if a > 0:
            tau_hat = float(np.clip(-b / (2 * a), x[0], x[-1]))
    return {"tau": tau_hat, "taus": taus, "score": scores}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x4, times = np.asarray(x4, float), np.asarray(times, float)
    return x4[:2] + times[:, None] * x4[2:4]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    v = np.asarray(vel_hist, float)
    steps = int(round(window / dt))
    if dt <= 0 or steps < 1 or len(v) <= steps:
        return 0.0
    va, vb = v[-1 - steps], v[-1]
    if np.linalg.norm(va) < 1.0 or np.linalg.norm(vb) < 1.0:
        return 0.0
    ya, yb = math.atan2(va[1], va[0]), math.atan2(vb[1], vb[0])
    return float(wrap_angle(yb - ya) / (steps * dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x4, times = np.asarray(x4, float), np.asarray(times, float)
    if abs(omega) < 1e-12:
        return predict_cv(x4, times)
    speed = float(np.hypot(x4[2], x4[3]))
    yaw0 = math.atan2(x4[3], x4[2])
    out = []
    for target in times:
        pos = x4[:2].astype(float).copy()
        t = 0.0
        while t < target - 1e-12:
            step = min(0.05, float(target) - t)
            mid = t + step / 2
            yaw = yaw0 + omega * mid if math.isinf(tau) else yaw0 + omega * tau * (1 - math.exp(-mid / tau))
            pos += speed * step * np.array([math.cos(yaw), math.sin(yaw)])
            t += step
        out.append(pos)
    return np.asarray(out).reshape(-1, 2)
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x4, times = np.asarray(x4, float), np.asarray(times, float)
    s, d, yaw = road.project(x4[0], x4[1])
    c, sn = math.cos(yaw), math.sin(yaw)
    vs = x4[2] * c + x4[3] * sn
    vd = -x4[2] * sn + x4[3] * c
    lane = int(road.lane_index(d))
    targets = [float(road.lane_d(lane)),
               float(road.lane_d(min(lane + 1, road.lanes - 1))),
               float(road.lane_d(max(lane - 1, 0)))]
    modes = np.empty((3, len(times), 2), float)
    for k, target_d in enumerate(targets):
        T = 2.0 if k == 0 else t_change
        u = np.clip(times / max(T, 1e-12), 0.0, 1.0)
        smooth = u**3 * (10 - 15 * u + 6 * u**2)
        ds = s + vs * times
        dd = d + (target_d - d) * smooth
        xx, yy, _ = road.to_xy(ds, dd)
        modes[k] = np.stack([xx, yy], axis=1)
    lane_probs = np.asarray(prior, float).copy()
    lane_probs[1] = 0.0 if lane == road.lanes - 1 else lane_probs[1]
    lane_probs[2] = 0.0 if lane == 0 else lane_probs[2]
    means = np.array([0.0, v_lat, -v_lat])
    logp = np.full(3, -np.inf)
    ok = lane_probs > 0
    logp[ok] = np.log(lane_probs[ok]) - 0.5 * ((vd - means[ok]) / sigma_vd) ** 2
    if np.any(ok):
        logp[ok] -= np.max(logp[ok])
        prob = np.exp(logp)
        prob /= prob.sum()
    else:
        prob = np.array([1.0, 0.0, 0.0])
    if lane == road.lanes - 1:
        modes[1] = modes[0]
    if lane == 0:
        modes[2] = modes[0]
    return modes, prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes, prob, gt = np.asarray(modes, float), np.asarray(prob, float), np.asarray(gt, float)
    errors = np.linalg.norm(modes[:, -1] - gt[-1], axis=1)
    best = int(np.argmin(errors))
    min_fde = float(errors[best])
    return {"min_fde": min_fde, "best": best,
            "brier_min_fde": min_fde + (1 - float(prob[best])) ** 2}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    sensor_times = {}
    for code, name in enumerate(names):
        t = np.asarray(meas.get("t", []), float)
        sensor = np.asarray(meas.get("sensor", []), int)
        ts = np.unique(t[sensor == code]) if t.size == sensor.size else np.array([])
        sensor_times[code] = ts
    candidates = []
    threshold = 12.0
    for code, ts in sensor_times.items():
        if len(ts) > 1:
            gaps = np.diff(ts)
            long_gaps = np.flatnonzero(gaps > 1.0)
            if len(long_gaps):
                period = (0.1, 0.05, 0.1)[code]
                missing_scans = float(np.sum(gaps[long_gaps]) / period)
                score = missing_scans ** 2 / threshold
                first = int(long_gaps[0])
                candidates.append({"sensor": names[code], "type": "dropout", "onset": float(ts[first]),
                                   "score": score, "code": code, "estimate": None})
        row = rows.get(code, {})
        t = np.asarray(row.get("t", []), float)
        nu = np.asarray(row.get("nu", []), float)
        sd = np.asarray(row.get("sd", []), float)
        g = np.asarray(row.get("g", []), float)
        z_hat = np.asarray(row.get("z_hat", []), float)
        if nu.ndim != 2 or not len(nu):
            continue
        valid = np.isfinite(nu) & np.isfinite(sd) & (sd > 0)
        nn = np.where(valid, nu / np.where(sd > 0, sd, 1), 0.0)
        gn = np.where(valid, g / np.where(sd > 0, sd, 1), 0.0)
        for i in range(len(t)):
            tail, gt = nn[i:], gn[i:]
            n = len(tail)
            if n < 4:
                continue
            bias_stat = float(np.sum(tail, axis=0) @ np.sum(tail, axis=0) / n)
            denom = float(np.sum(gt * gt))
            dot = float(np.sum(gt * tail))
            tau_hat = dot / denom if denom > 1e-12 else 0.0
            latency_stat = dot * dot / denom if denom > 1e-12 and 0.1 < tau_hat < 1.0 else 0.0
            if bias_stat > threshold:
                mean_resid = np.mean(nu[i:], axis=0)
                bias = np.zeros(3)
                bias[:min(3, len(mean_resid))] = mean_resid[:3]
                scale = 1.0
                if code == 2 and z_hat.ndim == 2 and z_hat.shape[1] and abs(float(np.mean(z_hat[i:, 0]))) > 1e-6:
                    scale = 1.0 + float(mean_resid[0] / np.mean(z_hat[i:, 0]))
                    bias[0] = 0.0
                candidates.append({"sensor": names[code], "type": "bias", "onset": float(t[i]),
                                   "score": bias_stat / threshold, "code": code,
                                   "estimate": {"bias": bias, "scale": scale}})
            if latency_stat > threshold:
                candidates.append({"sensor": names[code], "type": "latency", "onset": float(t[i]),
                                   "score": latency_stat / threshold, "code": code,
                                   "estimate": float(tau_hat)})
    candidates.sort(key=lambda c: c["score"], reverse=True)
    candidates = [c for c in candidates if c["score"] > 1.0]
    if not candidates:
        return {"sensor": None, "type": None, "onset": None, "score": 0.0, "code": None,
                "estimate": None, "candidates": []}
    best = candidates[0]
    return {**best, "candidates": candidates}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    raise NotImplementedError("BONUS chưa làm")
    # END BONUS
