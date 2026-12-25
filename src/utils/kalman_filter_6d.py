"""6DoF 位姿卡尔曼滤波（匀速模型，dt = 1 帧）。

状态 mean（12 维）: [tx, ty, tz, r1, r2, r3, v_tx, v_ty, v_tz, w1, w2, w3]
  - t   : 物体在相机系中的平移（米）
  - r   : 名义旋转 R 的旋转向量 Log(R)（弧度）。只是 R 的存储形式，所有更新都通过旋转合成完成，
          因此不存在欧拉角 ±π 绕回和万向锁问题。
  - v_t : 平移速度（米/帧）
  - w   : 角速度（弧度/帧），左乘约定 R_{k+1} = Exp(w) R_k（相机系下的旋转增量）
covariance（12x12）定义在误差状态 [δt, δθ, δv_t, δw] 上，其中 δθ 为左扰动：R_true = Exp(δθ) R_nominal。

噪声参数全部是物理单位的常数：
  - 过程噪声：proc_std_*（每帧）
  - 6D 位姿观测噪声：meas_std_t / meas_std_rot 乘以 measurement_noise_scale（即 CLI 的 --kf_scale）。
    默认 0.06 m / 10°，kf_scale=0.05 时相当于 3 mm / 0.5°。
  - 2D 中心反投影得到的 xy 观测：std = xy_std_per_depth * depth，像素级误差随深度线性放大。

速度保留系数 vel_alpha_t / vel_alpha_rot ∈ [0, 1]：
  - 1.0：匀速外推（CV 模型）；0.0：不外推，速度状态始终为 0，等价于随机游走模型。
  - 默认平移匀速外推（vel_alpha_t=1.0）、旋转不外推（vel_alpha_rot=0.0，过程噪声 proc_std_rot=3°/帧，
    旋转近似直通精修结果）。这是闭环实测的结论：对近似旋转对称的物体（如 ball），绕对称轴的旋转
    不可观测，精修器无法纠正该方向的初值，匀速外推角速度会让它沿该轴随机游走，旋转抖动约涨 3 倍；
    而箱体类物体在两种设置下指标持平。需要旋转外推时显式传 vel_alpha_rot=1.0、proc_std_rot≈0.5°。
"""
import numpy as np
import scipy.linalg
from scipy.spatial.transform import Rotation

try:
    from config import DEFAULT_KF_DT_MAX_S, DEFAULT_KF_DT_MIN_S, DEFAULT_KF_NOMINAL_DT_S
except ImportError:
    from src.config import DEFAULT_KF_DT_MAX_S, DEFAULT_KF_DT_MIN_S, DEFAULT_KF_NOMINAL_DT_S


class KalmanFilter6D:

    def __init__(
            self,
            measurement_noise_scale: float = 1.0,
            *,
            vel_alpha_t: float = 1.0,
            vel_alpha_rot: float = 0.0,
            proc_std_t: float = 0.003,
            proc_std_rot: float = np.deg2rad(3.0),
            proc_std_vt: float = 0.005,
            proc_std_w: float = np.deg2rad(1.0),
            meas_std_t: float = 0.06,
            meas_std_rot: float = np.deg2rad(10.0),
            xy_std_per_depth: float = 0.02,
            init_std_t: float = 0.01,
            init_std_rot: float = np.deg2rad(2.0),
            init_std_vt: float = 0.01,
            init_std_w: float = np.deg2rad(2.0),
            continuous_axes: np.ndarray | None = None,
            sym_axis_meas_std_rad: float | None = None,
            sym_axis_proc_std_rad: float | None = None,
            nominal_dt_s: float = DEFAULT_KF_NOMINAL_DT_S,
    ):
        ndim, dt = 6, 1.0
        self.nominal_dt_s = float(nominal_dt_s)
        if not np.isfinite(self.nominal_dt_s) or self.nominal_dt_s <= 0.0:
            raise ValueError("nominal_dt_s 必须为有限正数")
        # 状态转移 F（12x12）：位姿 += α·速度；速度 ← α·速度（α=1 为匀速模型，α=0 为随机游走）
        alphas = [vel_alpha_t] * 3 + [vel_alpha_rot] * 3
        self._motion_mat = np.eye(2 * ndim)
        for i, a in enumerate(alphas):
            self._motion_mat[i, ndim + i] = a * dt
            self._motion_mat[ndim + i, ndim + i] = a
        # 观测矩阵：6D 位姿观测 H（6x12）、xy 观测 H_xy（2x12）
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._update_mat_xy = np.zeros((2, 2 * ndim))
        self._update_mat_xy[0, 0] = 1.0
        self._update_mat_xy[1, 1] = 1.0

        self._measurement_noise_scale = float(measurement_noise_scale)
        self.vel_alpha_t = vel_alpha_t
        self.vel_alpha_rot = vel_alpha_rot
        self.proc_std_t = proc_std_t
        self.proc_std_rot = proc_std_rot
        self.proc_std_vt = proc_std_vt
        self.proc_std_w = proc_std_w
        self.meas_std_t = meas_std_t
        self.meas_std_rot = meas_std_rot
        self.xy_std_per_depth = xy_std_per_depth
        self.init_std_t = init_std_t
        self.init_std_rot = init_std_rot
        self.init_std_vt = init_std_vt
        self.init_std_w = init_std_w

        if not np.isfinite(self._measurement_noise_scale) or self._measurement_noise_scale <= 0:
            raise ValueError("measurement_noise_scale 必须为有限正数")
        if not (0.0 <= vel_alpha_t <= 1.0 and 0.0 <= vel_alpha_rot <= 1.0):
            raise ValueError("vel_alpha_* 必须在 [0, 1] 内")
        for name in ("proc_std_t", "proc_std_rot", "proc_std_vt", "proc_std_w", "meas_std_t", "meas_std_rot",
                     "xy_std_per_depth", "init_std_t", "init_std_rot", "init_std_vt", "init_std_w"):
            val = getattr(self, name)
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"{name} 必须为有限正数")

        if sym_axis_proc_std_rad is not None:
            self.sym_axis_proc_std_rad = float(sym_axis_proc_std_rad)
            if not np.isfinite(self.sym_axis_proc_std_rad) or self.sym_axis_proc_std_rad <= 0.0:
                raise ValueError("sym_axis_proc_std_rad 必须为有限正数")
        else:
            self.sym_axis_proc_std_rad = float(np.deg2rad(0.3))

        self._sym_axis_meas_std_explicit = sym_axis_meas_std_rad is not None
        if sym_axis_meas_std_rad is not None:
            self.sym_axis_meas_std_rad = float(sym_axis_meas_std_rad)
            if not np.isfinite(self.sym_axis_meas_std_rad) or self.sym_axis_meas_std_rad <= 0.0:
                raise ValueError("sym_axis_meas_std_rad 必须为有限正数")
        else:
            self.sym_axis_meas_std_rad = self._compute_default_sym_axis_meas_std()

        self._sym_proj_obj = None
        self._sym_basis_dim = 0
        self._primary_sym_axis = None
        self.continuous_axes = np.zeros((0, 3), dtype=np.float64)
        if continuous_axes is not None:
            axes = np.asarray(continuous_axes, dtype=np.float64)
            if axes.size == 0:
                if axes.ndim != 2 or axes.shape[1] != 3:
                    raise ValueError(f"空 continuous_axes 形状必须为 (0, 3)，收到 shape={axes.shape}")
            else:
                if axes.ndim == 1:
                    axes = axes.reshape(1, -1)
                if axes.ndim != 2 or axes.shape[1] != 3 or not np.all(np.isfinite(axes)):
                    raise ValueError(f"continuous_axes 必须为 (K, 3) 有限浮点数组，收到 shape={axes.shape}")
                norms = np.linalg.norm(axes, axis=1, keepdims=True)
                if np.any(norms < 1e-12):
                    raise ValueError("continuous_axes 包含零向量")
                unit_axes = axes / norms
                _, s_vals, vt = np.linalg.svd(unit_axes, full_matrices=False)
                basis = vt[s_vals > 1e-6]
                if len(basis) > 0:
                    self._sym_proj_obj = self._symmetrize(basis.T @ basis)
                    self._sym_basis_dim = int(len(basis))
                    if len(basis) == 1:
                        ax = basis[0]
                        self._primary_sym_axis = ax / float(np.linalg.norm(ax))
                    self.continuous_axes = unit_axes

    def _compute_default_sym_axis_meas_std(self) -> float:
        return float(
            max(np.deg2rad(15.0), 10.0 * self._measurement_noise_scale * self.meas_std_rot)
        )

    @property
    def measurement_noise_scale(self) -> float:
        return self._measurement_noise_scale

    @measurement_noise_scale.setter
    def measurement_noise_scale(self, value: float) -> None:
        v = float(value)
        if not np.isfinite(v) or v <= 0.0:
            raise ValueError("measurement_noise_scale 必须为有限正数")
        self._measurement_noise_scale = v
        if not getattr(self, "_sym_axis_meas_std_explicit", False):
            self.sym_axis_meas_std_rad = self._compute_default_sym_axis_meas_std()

    @property
    def has_continuous_axes(self) -> bool:
        return self._sym_proj_obj is not None

    def _sym_projectors(self, mean):
        R = self._rot(mean[3:6]).as_matrix()
        P_par = self._symmetrize(R @ self._sym_proj_obj @ R.T)
        P_perp = np.eye(3, dtype=np.float64) - P_par
        return P_par, P_perp

    # ---------- 旋转工具 ----------
    @staticmethod
    def _rot(rotvec):
        return Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64))

    @staticmethod
    def _depth_scale(mean):
        z = float(mean[2])
        return max(abs(z), 1e-2) if np.isfinite(z) else 1e-2

    def _align_measurement_rot(self, R_nom: np.ndarray, R_meas: np.ndarray) -> np.ndarray:
        """在 SO(3) 上将观测旋转按物体连续对称群规范对齐到距名义旋转最近的等价姿态。

        对单连续对称轴 a（物体坐标系），最大化 trace(R_nom^T @ R_meas @ Exp(phi * a))
        有解析闭式解 phi* = atan2(B, A)，彻底消除大自旋角向正交倾角轴的非线性交叉耦合。
        对 3 维完整球对称（trace >= 2.5）直接对齐至 R_nom；对 2 维正交子空间保持切空间各向异性投影契约。
        """
        if self._sym_proj_obj is None:
            return R_meas
        basis_dim = int(getattr(self, "_sym_basis_dim", 0))
        if basis_dim >= 3 or float(np.trace(self._sym_proj_obj)) >= 2.5:
            return R_nom
        if basis_dim != 1:
            return R_meas
        axis = getattr(self, "_primary_sym_axis", None)
        if axis is None:
            eigvals, eigvecs = np.linalg.eigh(self._sym_proj_obj)
            axis = eigvecs[:, int(np.argmax(eigvals))]
            axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        Q = R_nom.T @ R_meas
        A = float(np.trace(Q) - float(axis @ Q @ axis))
        B = float(
            (Q[1, 2] - Q[2, 1]) * axis[0]
            + (Q[2, 0] - Q[0, 2]) * axis[1]
            + (Q[0, 1] - Q[1, 0]) * axis[2]
        )
        phi = float(np.arctan2(B, A)) if np.hypot(A, B) > 1e-12 else 0.0
        return R_meas @ Rotation.from_rotvec(phi * axis).as_matrix()

    def residual(self, mean, measurement):
        """观测 ⊟ 名义状态：[t_m - t, Log(R_m_aligned R^{-1})]，旋转部分为切空间小量。"""
        m = np.asarray(measurement, dtype=np.float64).reshape(6)
        d_t = m[:3] - mean[:3]
        R_nom = self._rot(mean[3:6]).as_matrix()
        R_meas = self._rot(m[3:6]).as_matrix()
        if self._sym_proj_obj is not None:
            R_meas = self._align_measurement_rot(R_nom, R_meas)
        d_theta = Rotation.from_matrix(R_meas @ R_nom.T).as_rotvec()
        return np.r_[d_t, d_theta]

    def _apply_correction(self, mean, delta):
        """名义状态 ⊞ 误差状态：平移/速度线性相加，旋转左乘 Exp(δθ)。"""
        new_mean = np.array(mean, dtype=np.float64, copy=True)
        new_mean[0:3] += delta[0:3]
        new_mean[3:6] = (self._rot(delta[3:6]) * self._rot(mean[3:6])).as_rotvec()
        new_mean[6:12] += delta[6:12]
        return new_mean

    def _gain(self, covariance, update_mat, projected_cov):
        """K = P Hᵀ S⁻¹，优先 Cholesky 求解，失正定时自动对角正则或最小二乘兜底。"""
        S = self._symmetrize(projected_cov)
        rhs = np.dot(covariance, update_mat.T).T
        if not np.all(np.isfinite(S)) or not np.all(np.isfinite(rhs)):
            return np.zeros((covariance.shape[0], projected_cov.shape[0]), dtype=np.float64)
        try:
            chol_factor, lower = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
            return scipy.linalg.cho_solve((chol_factor, lower), rhs, check_finite=False).T
        except scipy.linalg.LinAlgError:
            eye_s = np.eye(S.shape[0], dtype=np.float64)
            for jitter in (1e-9, 1e-6, 1e-3):
                try:
                    chol_factor, lower = scipy.linalg.cho_factor(
                        S + jitter * eye_s, lower=True, check_finite=False
                    )
                    return scipy.linalg.cho_solve((chol_factor, lower), rhs, check_finite=False).T
                except scipy.linalg.LinAlgError:
                    continue
            return np.linalg.lstsq(S + 1e-3 * eye_s, rhs, rcond=None)[0].T

    @staticmethod
    def _symmetrize(cov):
        return 0.5 * (cov + cov.T)

    # ---------- 滤波步骤 ----------
    def initiate(self, measurement):
        """用首帧 6D 位姿 [t, rotvec] 初始化，速度置零。"""
        measurement = np.asarray(measurement, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(measurement)):
            raise ValueError(f"KF initiate 收到非有限观测值：{measurement}")
        mean = np.r_[measurement, np.zeros(6)]
        std = ([self.init_std_t] * 3 + [self.init_std_rot] * 3 +
               [self.init_std_vt] * 3 + [self.init_std_w] * 3)
        return mean, np.diag(np.square(std))

    def predict(self, mean, covariance, dt_s: float | None = None):
        """预测：支持按真实帧间隔 dt_s 缩放步长与过程噪声；dt_s=None 时退化为经典 1 帧步长。

        当 dt_s 显著大于正常帧间隔（如丢帧/卡顿）时自动钳位步长并衰减速度外推，避免平移过冲。
        """
        mean = np.asarray(mean, dtype=np.float64)
        if dt_s is None:
            step = 1.0
            a_t, a_r = self.vel_alpha_t, self.vel_alpha_rot
            motion_mat = self._motion_mat
        else:
            dt_val = float(dt_s)
            if not np.isfinite(dt_val) or dt_val <= 0.0:
                dt_val = self.nominal_dt_s
            dt_clamped = float(np.clip(dt_val, DEFAULT_KF_DT_MIN_S, DEFAULT_KF_DT_MAX_S))
            step = dt_clamped / self.nominal_dt_s
            # 长停顿（>0.25s）时速度额外衰减，避免按停顿前速度暴力外推
            pause_damp = 0.0 if dt_val > 0.5 else (1.0 if dt_val <= DEFAULT_KF_DT_MAX_S else max(0.0, 1.0 - (dt_val - DEFAULT_KF_DT_MAX_S) / 0.25))
            a_t = (self.vel_alpha_t ** step) * pause_damp
            a_r = (self.vel_alpha_rot ** step) * pause_damp
            motion_mat = np.eye(12, dtype=np.float64)
            for i in range(3):
                motion_mat[i, 6 + i] = a_t * step
                motion_mat[6 + i, 6 + i] = a_t
            for i in range(3, 6):
                motion_mat[i, 6 + i] = a_r * step
                motion_mat[6 + i, 6 + i] = a_r

        new_mean = mean.copy()
        new_mean[0:3] = mean[0:3] + (a_t * step) * mean[6:9]
        d_rot = self._rot((a_r * step) * mean[9:12])
        new_mean[3:6] = (d_rot * self._rot(mean[3:6])).as_rotvec()
        new_mean[6:9] = a_t * mean[6:9]
        new_mean[9:12] = a_r * mean[9:12]
        if a_r > 0.0:
            if motion_mat is self._motion_mat:
                motion_mat = motion_mat.copy()
            motion_mat[3:6, 3:6] = d_rot.as_matrix()

        noise_scale = float(np.sqrt(max(step, 0.25)))
        std = ([self.proc_std_t * noise_scale] * 3 + [self.proc_std_rot * noise_scale] * 3 +
               [self.proc_std_vt * noise_scale] * 3 + [self.proc_std_w * noise_scale] * 3)
        motion_cov = np.diag(np.square(std))
        if self._sym_proj_obj is not None:
            P_par, P_perp = self._sym_projectors(new_mean)
            motion_cov[3:6, 3:6] = (
                ((self.proc_std_rot * noise_scale) ** 2) * P_perp
                + ((self.sym_axis_proc_std_rad * noise_scale) ** 2) * P_par
            )
        new_cov = np.linalg.multi_dot((motion_mat, covariance, motion_mat.T)) + motion_cov
        return new_mean, self._symmetrize(new_cov)

    def _meas_cov(self, mean=None):
        s = self.measurement_noise_scale
        if self._sym_proj_obj is None:
            std = [s * self.meas_std_t] * 3 + [s * self.meas_std_rot] * 3
            return np.diag(np.square(std))
        if mean is None:
            raise ValueError("启用 continuous_axes 时 _meas_cov 需要当前状态 mean")
        P_par, P_perp = self._sym_projectors(mean)
        cov = np.diag(np.square([s * self.meas_std_t] * 3 + [0.0] * 3))
        cov[3:6, 3:6] = (
            ((s * self.meas_std_rot) ** 2) * P_perp
            + (self.sym_axis_meas_std_rad ** 2) * P_par
        )
        return self._symmetrize(cov)

    def _meas_cov_xy(self, mean):
        std_xy = [self.xy_std_per_depth * self._depth_scale(mean)] * 2
        return np.diag(np.square(std_xy))

    def project(self, mean, covariance):
        """6D 观测空间：返回名义位姿与 S = H P Hᵀ + R。"""
        innovation_cov = self._meas_cov(mean)
        projected_cov = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T)) + innovation_cov
        return np.array(mean[:6], dtype=np.float64, copy=True), self._symmetrize(projected_cov)

    def project_for_xy(self, mean, covariance):
        """xy 观测空间：噪声随深度线性放大，与横向偏移无关。"""
        innovation_cov = self._meas_cov_xy(mean)
        projected_cov = np.linalg.multi_dot((self._update_mat_xy, covariance, self._update_mat_xy.T)) + innovation_cov
        return np.array(mean[:2], dtype=np.float64, copy=True), self._symmetrize(projected_cov)

    def update(self, mean, covariance, measurement):
        """用完整 6D 位姿观测 [t, rotvec] 修正（Joseph 稳定协方差形式）。"""
        m_arr = np.asarray(measurement, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(m_arr)):
            return np.array(mean, dtype=np.float64, copy=True), self._symmetrize(np.array(covariance, dtype=np.float64, copy=True))
        meas_cov = self._meas_cov(mean)
        projected_cov = self._symmetrize(
            np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T)) + meas_cov
        )
        kalman_gain = self._gain(covariance, self._update_mat, projected_cov)
        innovation = self.residual(mean, m_arr)
        new_mean = self._apply_correction(mean, np.dot(kalman_gain, innovation))
        ikh = np.eye(covariance.shape[0]) - np.dot(kalman_gain, self._update_mat)
        new_cov = (
            np.linalg.multi_dot((ikh, covariance, ikh.T))
            + np.linalg.multi_dot((kalman_gain, meas_cov, kalman_gain.T))
        )
        return new_mean, self._symmetrize(new_cov)

    def update_from_xy(self, mean, covariance, measurement_xy):
        """只用 (tx, ty) 修正（Joseph 稳定协方差形式）。"""
        m_xy = np.asarray(measurement_xy, dtype=np.float64).reshape(2)
        if not np.all(np.isfinite(m_xy)):
            return np.array(mean, dtype=np.float64, copy=True), self._symmetrize(np.array(covariance, dtype=np.float64, copy=True))
        meas_cov = self._meas_cov_xy(mean)
        projected_mean = np.array(mean[:2], dtype=np.float64, copy=True)
        projected_cov = self._symmetrize(
            np.linalg.multi_dot((self._update_mat_xy, covariance, self._update_mat_xy.T)) + meas_cov
        )
        kalman_gain = self._gain(covariance, self._update_mat_xy, projected_cov)
        innovation = m_xy - projected_mean
        new_mean = self._apply_correction(mean, np.dot(kalman_gain, innovation))
        ikh = np.eye(covariance.shape[0]) - np.dot(kalman_gain, self._update_mat_xy)
        new_cov = (
            np.linalg.multi_dot((ikh, covariance, ikh.T))
            + np.linalg.multi_dot((kalman_gain, meas_cov, kalman_gain.T))
        )
        return new_mean, self._symmetrize(new_cov)
