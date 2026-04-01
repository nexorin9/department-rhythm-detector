"""科室节律异常检测模块

实现节律基线建模、高峰时刻偏移检测、科室类型标准化比较，
输出异常科室列表及偏移量。
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np

from config import (
    DEFAULT_DEPT_TYPE_MAPPING,
    DEPT_TYPES,
    PHASE_SHIFT_THRESHOLD_HOURS,
    COVERAGE_WARNING_THRESHOLD,
    HOURS_PER_DAY,
    NIGHT_START,
    NIGHT_END,
    NIGHT_RATIO_THRESHOLD_STD,
    PROJECT_ROOT,
)

logger = logging.getLogger(__name__)


class AnomalyDetectorError(Exception):
    """异常检测异常"""
    pass


class BaselineModel:
    """科室节律基线模型"""

    def __init__(
        self,
        dept_code: str,
        dept_type: str,
        peak_hour_mean: float,
        peak_hour_std: float,
        amplitude_mean: float,
        amplitude_std: float,
        hourly_means: np.ndarray,
        hourly_stds: np.ndarray,
        night_ratio_mean: float,
        night_ratio_std: float,
        sample_days: int,
        night_ratio_weekday_mean: float = 0.0,
        night_ratio_weekday_std: float = 0.0,
        night_ratio_holiday_mean: float = 0.0,
        night_ratio_holiday_std: float = 0.0,
        weekday_days: int = 0,
        holiday_days: int = 0,
    ):
        """初始化基线模型

        Args:
            dept_code: 科室代码
            dept_type: 科室类型
            peak_hour_mean: 高峰时刻均值
            peak_hour_std: 高峰时刻标准差
            amplitude_mean: 活动强度均值
            amplitude_std: 活动强度标准差
            hourly_means: 每小时活动量均值 (24,)
            hourly_stds: 每小时活动量标准差 (24,)
            night_ratio_mean: 夜间活动占比均值
            night_ratio_std: 夜间活动占比标准差
            sample_days: 样本天数
            night_ratio_weekday_mean: 工作日夜间活动占比均值
            night_ratio_weekday_std: 工作日夜间活动占比标准差
            night_ratio_holiday_mean: 节假日夜间活动占比均值
            night_ratio_holiday_std: 节假日夜间活动占比标准差
            weekday_days: 工作日天数
            holiday_days: 节假日天数
        """
        self.dept_code = dept_code
        self.dept_type = dept_type
        self.peak_hour_mean = peak_hour_mean
        self.peak_hour_std = peak_hour_std
        self.amplitude_mean = amplitude_mean
        self.amplitude_std = amplitude_std
        self.hourly_means = hourly_means
        self.hourly_stds = hourly_stds
        self.night_ratio_mean = night_ratio_mean
        self.night_ratio_std = night_ratio_std
        self.sample_days = sample_days
        self.night_ratio_weekday_mean = night_ratio_weekday_mean
        self.night_ratio_weekday_std = night_ratio_weekday_std
        self.night_ratio_holiday_mean = night_ratio_holiday_mean
        self.night_ratio_holiday_std = night_ratio_holiday_std
        self.weekday_days = weekday_days
        self.holiday_days = holiday_days

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "dept_code": self.dept_code,
            "dept_type": self.dept_type,
            "peak_hour_mean": float(self.peak_hour_mean),
            "peak_hour_std": float(self.peak_hour_std),
            "amplitude_mean": float(self.amplitude_mean),
            "amplitude_std": float(self.amplitude_std),
            "hourly_means": [float(v) for v in self.hourly_means],
            "hourly_stds": [float(v) for v in self.hourly_stds],
            "night_ratio_mean": float(self.night_ratio_mean),
            "night_ratio_std": float(self.night_ratio_std),
            "sample_days": self.sample_days,
            "night_ratio_weekday_mean": float(self.night_ratio_weekday_mean),
            "night_ratio_weekday_std": float(self.night_ratio_weekday_std),
            "night_ratio_holiday_mean": float(self.night_ratio_holiday_mean),
            "night_ratio_holiday_std": float(self.night_ratio_holiday_std),
            "weekday_days": self.weekday_days,
            "holiday_days": self.holiday_days,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "BaselineModel":
        """从字典创建"""
        return cls(
            dept_code=data["dept_code"],
            dept_type=data["dept_type"],
            peak_hour_mean=data["peak_hour_mean"],
            peak_hour_std=data["peak_hour_std"],
            amplitude_mean=data["amplitude_mean"],
            amplitude_std=data["amplitude_std"],
            hourly_means=np.array(data["hourly_means"]),
            hourly_stds=np.array(data["hourly_stds"]),
            night_ratio_mean=data["night_ratio_mean"],
            night_ratio_std=data["night_ratio_std"],
            sample_days=data["sample_days"],
            night_ratio_weekday_mean=data.get("night_ratio_weekday_mean", 0.0),
            night_ratio_weekday_std=data.get("night_ratio_weekday_std", 0.0),
            night_ratio_holiday_mean=data.get("night_ratio_holiday_mean", 0.0),
            night_ratio_holiday_std=data.get("night_ratio_holiday_std", 0.0),
            weekday_days=data.get("weekday_days", 0),
            holiday_days=data.get("holiday_days", 0),
        )


class AnomalyResult:
    """异常检测结果"""

    def __init__(
        self,
        dept_code: str,
        dept_type: str,
        anomaly_type: str,
        severity: str,
        details: Dict,
        drift_amount: Optional[float] = None,
    ):
        """初始化异常结果

        Args:
            dept_code: 科室代码
            dept_type: 科室类型
            anomaly_type: 异常类型 (phase_shift, amplitude_change, night_anomaly, coverage_low, monthly_change)
            severity: 严重程度 (low, medium, high, critical)
            details: 详细描述
            drift_amount: 偏移量（相位偏移小时数或幅度变化百分比）
        """
        self.dept_code = dept_code
        self.dept_type = dept_type
        self.anomaly_type = anomaly_type
        self.severity = severity
        self.details = details
        self.drift_amount = drift_amount

    def to_dict(self) -> Dict:
        """转换为字典"""
        result = {
            "dept_code": self.dept_code,
            "dept_type": self.dept_type,
            "anomaly_type": self.anomaly_type,
            "severity": self.severity,
            "details": self.details,
        }
        if self.drift_amount is not None:
            result["drift_amount"] = self.drift_amount
        return result


class MonthlyChangeResult:
    """月度变化检测结果"""

    def __init__(
        self,
        dept_code: str,
        dept_type: str,
        change_type: str,
        severity: str,
        current_period: str,
        previous_period: str,
        details: Dict,
        change_amount: Optional[float] = None,
    ):
        """初始化月度变化结果

        Args:
            dept_code: 科室代码
            dept_type: 科室类型
            change_type: 变化类型 (fingerprint_drift, amplitude_sudden_change, period_expansion)
            severity: 严重程度 (low, medium, high, critical)
            current_period: 当前周期 (YYYY-MM)
            previous_period: 上期周期 (YYYY-MM)
            details: 详细描述
            change_amount: 变化量（相似度差值或变化百分比）
        """
        self.dept_code = dept_code
        self.dept_type = dept_type
        self.change_type = change_type
        self.severity = severity
        self.current_period = current_period
        self.previous_period = previous_period
        self.details = details
        self.change_amount = change_amount

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "dept_code": self.dept_code,
            "dept_type": self.dept_type,
            "change_type": self.change_type,
            "severity": self.severity,
            "current_period": self.current_period,
            "previous_period": self.previous_period,
            "details": self.details,
            "change_amount": self.change_amount,
        }


class AnomalyDetector:
    """科室节律异常检测器"""

    def __init__(
        self,
        dept_type_mapping: Optional[Dict[str, str]] = None,
        baseline_months: int = 3,
        phase_shift_threshold: float = PHASE_SHIFT_THRESHOLD_HOURS,
        coverage_threshold: float = COVERAGE_WARNING_THRESHOLD,
    ):
        """初始化检测器

        Args:
            dept_type_mapping: 科室代码到科室类型的映射
            baseline_months: 基线建模使用的历史月数
            phase_shift_threshold: 高峰时刻偏移检测阈值（小时）
            coverage_threshold: 数据覆盖率警告阈值
        """
        self.dept_type_mapping = dept_type_mapping or DEFAULT_DEPT_TYPE_MAPPING
        self.baseline_months = baseline_months
        self.phase_shift_threshold = phase_shift_threshold
        self.coverage_threshold = coverage_threshold

        # 基线模型存储
        self.baselines: Dict[str, BaselineModel] = {}
        self.type_baselines: Dict[str, BaselineModel] = {}

        # 夜间时段
        self.night_hours = set(range(22, 24)) | set(range(0, 6))

    def get_dept_type(self, dept_code: str) -> str:
        """获取科室类型"""
        return self.dept_type_mapping.get(dept_code, "未知")

    def _is_night_hour(self, hour: int) -> bool:
        """判断是否为夜间时段"""
        return hour in self.night_hours

    def _calculate_night_ratio(self, hourly_vector: np.ndarray) -> float:
        """计算夜间活动占比

        Args:
            hourly_vector: 24 小时活动向量

        Returns:
            夜间活动占比 (0-1)
        """
        total = np.sum(hourly_vector)
        if total == 0:
            return 0.0
        night_activity = sum(hourly_vector[h] for h in self.night_hours if h < len(hourly_vector))
        return night_activity / total

    def _circular_mean(self, hours: np.ndarray) -> float:
        """计算循环均值（适用于小时角度）

        Args:
            hours: 小时数组

        Returns:
            循环均值 (0-24)
        """
        if len(hours) == 0:
            return 0.0

        # 转换为角度
        angles = hours / 24 * 2 * np.pi

        # 计算向量均值
        x = np.mean(np.cos(angles))
        y = np.mean(np.sin(angles))

        # 转换回小时
        mean_angle = np.arctan2(y, x)
        mean_hour = (mean_angle / (2 * np.pi) * 24) % 24

        return mean_hour

    def _circular_std(self, hours: np.ndarray, mean_hour: float) -> float:
        """计算循环标准差

        Args:
            hours: 小时数组
            mean_hour: 循环均值

        Returns:
            循环标准差
        """
        if len(hours) <= 1:
            return 0.0

        # 转换为角度
        angles = hours / 24 * 2 * np.pi
        mean_angle = mean_hour / 24 * 2 * np.pi

        # 计算角度差
        diff = np.arctan2(np.sin(angles - mean_angle), np.cos(angles - mean_angle))

        # 转换为小时标准差
        return float(np.std(diff) / (2 * np.pi) * 24)

    def _hour_difference(self, hour1: float, hour2: float) -> float:
        """计算两个小时之间的最短差异（考虑循环性）

        Args:
            hour1: 第一个小时
            hour2: 第二个小时

        Returns:
            差异值 (-12 to 12)
        """
        diff = hour1 - hour2
        if diff > 12:
            diff -= 24
        elif diff < -12:
            diff += 24
        return diff

    def build_baseline(
        self,
        aggregated_df: pd.DataFrame,
        dept_code: str,
        holidays: Optional[List[str]] = None,
    ) -> BaselineModel:
        """为单个科室建立节律基线

        Args:
            aggregated_df: 聚合后的 DataFrame
            dept_code: 科室代码
            holidays: 节假日日期列表 (YYYY-MM-DD 格式)，用于区分工作日/节假日

        Returns:
            基线模型
        """
        dept_data = aggregated_df[aggregated_df["dept_code"] == dept_code]

        if dept_data.empty:
            raise AnomalyDetectorError(f"科室 {dept_code} 无数据")

        dept_type = self.get_dept_type(dept_code)

        # 获取所有日期
        dates = dept_data["date"].unique()

        # 收集每日高峰时刻和振幅
        daily_peak_hours = []
        daily_amplitudes = []
        hourly_means = np.zeros(HOURS_PER_DAY)
        hourly_counts = np.zeros(HOURS_PER_DAY)
        total_night_ratio = 0.0

        # 工作日/节假日夜间占比分别统计
        weekday_night_ratios = []
        holiday_night_ratios = []
        weekday_days = 0
        holiday_days = 0

        # 转换为集合便于查找
        holiday_set = set(holidays) if holidays else set()

        for date in dates:
            day_data = dept_data[dept_data["date"] == date]

            # 构建当日 24 小时向量
            hourly_vector = np.zeros(HOURS_PER_DAY)
            for _, row in day_data.iterrows():
                hour = int(row["hour"])
                count = int(row["count"])
                if 0 <= hour < HOURS_PER_DAY:
                    hourly_vector[hour] = count

            # 计算当日高峰时刻（向量加权的角度均值）
            total_activity = np.sum(hourly_vector)
            if total_activity > 0:
                weighted_sum = sum(h * hourly_vector[h] for h in range(HOURS_PER_DAY))
                peak_hour = weighted_sum / total_activity
                daily_peak_hours.append(peak_hour)

                # 当日振幅（归一化到最大值）
                max_activity = np.max(hourly_vector)
                if max_activity > 0:
                    amplitude = total_activity / (max_activity * HOURS_PER_DAY)
                    daily_amplitudes.append(amplitude)

            # 累加用于计算平均每小时活动量
            hourly_means += hourly_vector
            hourly_counts += 1

            # 计算夜间占比
            night_ratio = self._calculate_night_ratio(hourly_vector)
            total_night_ratio += night_ratio

            # 判断工作日/节假日
            date_str = str(date)
            is_holiday = date_str in holiday_set
            # 简单判断：周末(5=Saturday, 6=Sunday) 或配置的节假日
            weekday_num = pd.Timestamp(date).weekday()
            is_weekend = weekday_num >= 5

            if is_holiday or is_weekend:
                holiday_night_ratios.append(night_ratio)
                holiday_days += 1
            else:
                weekday_night_ratios.append(night_ratio)
                weekday_days += 1

        # 计算基线统计量
        sample_days = len(dates)

        # 平均每小时活动量
        hourly_means = hourly_means / np.maximum(hourly_counts, 1)

        # 每小时标准差
        hourly_stds = np.zeros(HOURS_PER_DAY)
        for date in dates:
            day_data = dept_data[dept_data["date"] == date]
            hourly_vector = np.zeros(HOURS_PER_DAY)
            for _, row in day_data.iterrows():
                hour = int(row["hour"])
                count = int(row["count"])
                if 0 <= hour < HOURS_PER_DAY:
                    hourly_vector[hour] = count
            hourly_stds += (hourly_vector - hourly_means) ** 2
        hourly_stds = np.sqrt(hourly_stds / np.maximum(hourly_counts - 1, 1))

        # 高峰时刻循环均值和标准差
        if daily_peak_hours:
            peak_hour_mean = self._circular_mean(np.array(daily_peak_hours))
            peak_hour_std = self._circular_std(np.array(daily_peak_hours), peak_hour_mean)
        else:
            peak_hour_mean = 0.0
            peak_hour_std = 0.0

        # 振幅均值和标准差
        if daily_amplitudes:
            amplitude_mean = np.mean(daily_amplitudes)
            amplitude_std = np.std(daily_amplitudes)
        else:
            amplitude_mean = 0.0
            amplitude_std = 0.0

        # 夜间占比均值和标准差
        if sample_days > 0:
            night_ratio_mean = total_night_ratio / sample_days
        else:
            night_ratio_mean = 0.0
        night_ratio_std = 0.0  # 简化：暂不使用夜间占比标准差

        # 工作日/节假日夜间占比统计
        night_ratio_weekday_mean = np.mean(weekday_night_ratios) if weekday_night_ratios else 0.0
        night_ratio_weekday_std = np.std(weekday_night_ratios) if len(weekday_night_ratios) > 1 else 0.0
        night_ratio_holiday_mean = np.mean(holiday_night_ratios) if holiday_night_ratios else 0.0
        night_ratio_holiday_std = np.std(holiday_night_ratios) if len(holiday_night_ratios) > 1 else 0.0

        baseline = BaselineModel(
            dept_code=dept_code,
            dept_type=dept_type,
            peak_hour_mean=peak_hour_mean,
            peak_hour_std=peak_hour_std,
            amplitude_mean=amplitude_mean,
            amplitude_std=amplitude_std,
            hourly_means=hourly_means,
            hourly_stds=hourly_stds,
            night_ratio_mean=night_ratio_mean,
            night_ratio_std=night_ratio_std,
            sample_days=sample_days,
            night_ratio_weekday_mean=night_ratio_weekday_mean,
            night_ratio_weekday_std=night_ratio_weekday_std,
            night_ratio_holiday_mean=night_ratio_holiday_mean,
            night_ratio_holiday_std=night_ratio_holiday_std,
            weekday_days=weekday_days,
            holiday_days=holiday_days,
        )

        logger.info(f"科室 {dept_code} 基线建模完成: peak={peak_hour_mean:.2f}h, amplitude={amplitude_mean:.3f}, night_ratio={night_ratio_mean:.3f}")

        return baseline

    def build_all_baselines(
        self,
        aggregated_df: pd.DataFrame,
        holidays: Optional[List[str]] = None,
    ) -> Dict[str, BaselineModel]:
        """为所有科室建立基线

        Args:
            aggregated_df: 聚合后的 DataFrame
            holidays: 节假日日期列表 (YYYY-MM-DD 格式)

        Returns:
            科室代码到基线模型的映射
        """
        dept_codes = aggregated_df["dept_code"].unique()
        baselines = {}

        for dept_code in dept_codes:
            try:
                baseline = self.build_baseline(aggregated_df, dept_code, holidays)
                baselines[dept_code] = baseline
            except AnomalyDetectorError as e:
                logger.warning(f"科室 {dept_code} 基线建模失败: {e}")

        self.baselines = baselines
        logger.info(f"共建立 {len(baselines)} 个科室基线")

        # 建立类型基线
        self._build_type_baselines()

        return baselines

    def _build_type_baselines(self) -> None:
        """建立科室类型基线（同类科室的平均）"""
        type_data: Dict[str, List[BaselineModel]] = {}

        for dept_code, baseline in self.baselines.items():
            dept_type = baseline.dept_type
            if dept_type not in type_data:
                type_data[dept_type] = []
            type_data[dept_type].append(baseline)

        self.type_baselines = {}

        for dept_type, baselines in type_data.items():
            if len(baselines) == 0:
                continue

            # 同类型科室的平均基线
            avg_peak_hour = self._circular_mean(
                np.array([b.peak_hour_mean for b in baselines])
            )
            avg_amplitude = np.mean([b.amplitude_mean for b in baselines])
            avg_hourly_means = np.mean([b.hourly_means for b in baselines], axis=0)
            avg_night_ratio = np.mean([b.night_ratio_mean for b in baselines])

            # 创建类型基线（使用"类型名_平均"作为标识）
            type_baseline = BaselineModel(
                dept_code=dept_type,
                dept_type=dept_type,
                peak_hour_mean=avg_peak_hour,
                peak_hour_std=np.mean([b.peak_hour_std for b in baselines]),
                amplitude_mean=avg_amplitude,
                amplitude_std=np.mean([b.amplitude_std for b in baselines]),
                hourly_means=avg_hourly_means,
                hourly_stds=np.zeros(HOURS_PER_DAY),  # 简化
                night_ratio_mean=avg_night_ratio,
                night_ratio_std=0.0,
                sample_days=int(np.mean([b.sample_days for b in baselines])),
            )

            self.type_baselines[dept_type] = type_baseline

        logger.info(f"共建立 {len(self.type_baselines)} 个科室类型基线")

    def detect_phase_shift(
        self,
        current_peak_hour: float,
        baseline: BaselineModel,
    ) -> Tuple[bool, float]:
        """检测高峰时刻偏移

        Args:
            current_peak_hour: 当前高峰时刻
            baseline: 基线模型

        Returns:
            (是否异常, 偏移量小时数)
        """
        drift = abs(self._hour_difference(current_peak_hour, baseline.peak_hour_mean))

        # 考虑标准差：如果漂移超过阈值或者超过3倍标准差，则异常
        adjusted_threshold = max(
            self.phase_shift_threshold,
            3 * baseline.peak_hour_std if baseline.peak_hour_std > 0 else self.phase_shift_threshold
        )

        is_anomaly = drift > adjusted_threshold

        return is_anomaly, drift

    def detect_amplitude_change(
        self,
        current_amplitude: float,
        baseline: BaselineModel,
    ) -> Tuple[bool, float]:
        """检测活动强度变化

        Args:
            current_amplitude: 当前活动强度
            baseline: 基线模型

        Returns:
            (是否异常, 变化百分比)
        """
        try:
            if baseline.amplitude_mean == 0:
                # 基线为0时，只有当当前值非0才可能异常
                if current_amplitude > 0:
                    return True, 100.0
                return False, 0.0

            change_ratio = (current_amplitude - baseline.amplitude_mean) / baseline.amplitude_mean

            # 变化超过30%视为异常
            is_anomaly = abs(change_ratio) > 0.30

            return is_anomaly, change_ratio * 100
        except Exception as e:
            logger.error(f"活动强度变化检测失败: {e}")
            return False, 0.0

    def detect_night_anomaly(
        self,
        current_night_ratio: float,
        baseline: BaselineModel,
        is_holiday: bool = False,
    ) -> Tuple[bool, float]:
        """检测夜间活动异常

        Args:
            current_night_ratio: 当前夜间活动占比
            baseline: 基线模型
            is_holiday: 当前是否为节假日

        Returns:
            (是否异常, 异常程度百分比)
        """
        # 根据工作日/节假日选择对应基线
        if is_holiday:
            baseline_night_ratio = baseline.night_ratio_holiday_mean
            baseline_night_std = baseline.night_ratio_holiday_std
        else:
            baseline_night_ratio = baseline.night_ratio_weekday_mean
            baseline_night_std = baseline.night_ratio_weekday_std

        # 如果没有足够的样本，使用总体基线
        if baseline_night_ratio == 0:
            baseline_night_ratio = baseline.night_ratio_mean
            baseline_night_std = baseline.night_ratio_std

        # 计算偏离程度
        if baseline_night_ratio == 0:
            if current_night_ratio > 0:
                # 基线为0但当前有夜间活动，异常
                return True, 100.0
            return False, 0.0

        # 计算 z-score
        if baseline_night_std > 0:
            z_score = (current_night_ratio - baseline_night_ratio) / baseline_night_std
        else:
            # 没有标准差，使用简单比例
            z_score = (current_night_ratio - baseline_night_ratio) / baseline_night_ratio if baseline_night_ratio > 0 else 0

        # 超过阈值倍数视为异常
        threshold = NIGHT_RATIO_THRESHOLD_STD
        is_anomaly = z_score > threshold

        # 异常程度（相对于基线的百分比）
        drift_percent = ((current_night_ratio - baseline_night_ratio) / baseline_night_ratio) * 100 if baseline_night_ratio > 0 else 0

        return is_anomaly, drift_percent

    def _calculate_night_severity(
        self,
        z_score: float,
        current_ratio: float,
        baseline_ratio: float,
    ) -> str:
        """计算夜间异常严重程度

        Args:
            z_score: z分数
            current_ratio: 当前夜间占比
            baseline_ratio: 基线夜间占比

        Returns:
            严重程度 (low, medium, high, critical)
        """
        # 计算超出比例
        if baseline_ratio > 0:
            exceed_ratio = (current_ratio - baseline_ratio) / baseline_ratio
        else:
            exceed_ratio = 1.0 if current_ratio > 0 else 0.0

        if z_score > 5 or exceed_ratio > 2.0:
            return "critical"
        elif z_score > 4 or exceed_ratio > 1.5:
            return "high"
        elif z_score > 3 or exceed_ratio > 1.0:
            return "medium"
        elif z_score > 2:
            return "low"
        return "info"

    def _compute_cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的余弦相似度

        Args:
            vec1: 第一个向量
            vec2: 第二个向量

        Returns:
            余弦相似度 (-1 to 1)
        """
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def compute_fingerprint_cosine_similarity(
        self,
        fingerprint1: Dict,
        fingerprint2: Dict,
    ) -> float:
        """计算两个节律指纹的余弦相似度

        Args:
            fingerprint1: 第一个指纹（包含 hourly_distribution）
            fingerprint2: 第二个指纹（包含 hourly_distribution）

        Returns:
            余弦相似度 (0 to 1，1=完全相同)
        """
        vec1 = np.array(fingerprint1.get("hourly_distribution", []))
        vec2 = np.array(fingerprint2.get("hourly_distribution", []))

        if len(vec1) == 0 or len(vec2) == 0:
            return 0.0

        # 归一化后计算相似度
        vec1_norm = vec1 / np.max(vec1) if np.max(vec1) > 0 else vec1
        vec2_norm = vec2 / np.max(vec2) if np.max(vec2) > 0 else vec2

        similarity = self._compute_cosine_similarity(vec1_norm, vec2_norm)
        # 将 -1..1 转换到 0..1
        return (similarity + 1) / 2

    def detect_fingerprint_monthly_drift(
        self,
        current_fingerprint: Dict,
        previous_fingerprint: Dict,
        similarity_threshold: float = 0.85,
    ) -> Tuple[bool, float]:
        """检测月度指纹漂移

        Args:
            current_fingerprint: 当前月度指纹
            previous_fingerprint: 上月指纹
            similarity_threshold: 相似度阈值，低于此值视为显著变化

        Returns:
            (是否显著变化, 相似度值)
        """
        similarity = self.compute_fingerprint_cosine_similarity(
            current_fingerprint, previous_fingerprint
        )

        # 相似度低于阈值视为显著变化
        is_significant = similarity < similarity_threshold

        return is_significant, similarity

    def detect_amplitude_monthly_sudden_change(
        self,
        current_amplitude: float,
        previous_amplitude: float,
        change_threshold: float = 0.30,
    ) -> Tuple[bool, float]:
        """检测月度活动强度突变

        Args:
            current_amplitude: 当前月活动强度
            previous_amplitude: 上月活动强度
            change_threshold: 变化阈值（30%）

        Returns:
            (是否突变, 变化百分比)
        """
        if previous_amplitude == 0:
            if current_amplitude > 0:
                return True, 100.0
            return False, 0.0

        change_ratio = (current_amplitude - previous_amplitude) / previous_amplitude
        change_percent = change_ratio * 100

        is_sudden = abs(change_ratio) > change_threshold

        return is_sudden, change_percent

    def detect_activity_period_expansion(
        self,
        current_hourly: np.ndarray,
        previous_hourly: np.ndarray,
        active_threshold: float = 0.1,
        expansion_ratio_threshold: float = 0.5,
    ) -> Tuple[bool, float]:
        """检测活动时段扩展

        Args:
            current_hourly: 当前月每小时活动向量
            previous_hourly: 上月每小时活动向量
            active_threshold: 判定为"活跃"的阈值（归一化后最大值的一定比例）
            expansion_ratio_threshold: 扩展比例阈值

        Returns:
            (是否扩展, 扩展比例)
        """
        # 归一化
        current_norm = current_hourly / np.max(current_hourly) if np.max(current_hourly) > 0 else current_hourly
        previous_norm = previous_hourly / np.max(previous_hourly) if np.max(previous_hourly) > 0 else previous_hourly

        # 找出活跃小时（超过阈值的时段）
        current_active = set(np.where(current_norm > active_threshold)[0])
        previous_active = set(np.where(previous_norm > active_threshold)[0])

        if len(previous_active) == 0:
            # 上月无活跃时段，无法判断扩展
            return False, 0.0

        # 新增的活跃小时
        new_active = current_active - previous_active

        # 计算扩展比例
        expansion_ratio = len(new_active) / len(previous_active)

        is_expanded = expansion_ratio > expansion_ratio_threshold

        return is_expanded, expansion_ratio

    def _calculate_monthly_change_severity(
        self,
        change_type: str,
        change_amount: float,
    ) -> str:
        """计算月度变化的严重程度

        Args:
            change_type: 变化类型
            change_amount: 变化量

        Returns:
            严重程度 (low, medium, high, critical)
        """
        if change_type == "fingerprint_drift":
            # 相似度越低越严重
            similarity = change_amount
            if similarity < 0.5:
                return "critical"
            elif similarity < 0.65:
                return "high"
            elif similarity < 0.75:
                return "medium"
            else:
                return "low"
        elif change_type == "amplitude_sudden_change":
            # 变化百分比越大越严重
            change_abs = abs(change_amount)
            if change_abs > 80:
                return "critical"
            elif change_abs > 60:
                return "high"
            elif change_abs > 40:
                return "medium"
            else:
                return "low"
        elif change_type == "period_expansion":
            # 扩展比例越大越严重
            if change_amount > 1.5:
                return "critical"
            elif change_amount > 1.0:
                return "high"
            elif change_amount > 0.5:
                return "medium"
            else:
                return "low"
        return "medium"

    def detect_monthly_changes(
        self,
        monthly_fingerprints: Dict[str, Dict],
        current_period: str,
        previous_period: str,
    ) -> List[MonthlyChangeResult]:
        """检测月度环比变化

        Args:
            monthly_fingerprints: 月度指纹数据，格式：
                {
                    "YYYY-MM": {
                        "dept_code": {
                            "hourly_distribution": [...],
                            "peak_hour": float,
                            "amplitude": float,
                            ...
                        }
                    }
                }
            current_period: 当前周期 (YYYY-MM)
            previous_period: 上期周期 (YYYY-MM)

        Returns:
            月度变化结果列表
        """
        changes: List[MonthlyChangeResult] = []

        if current_period not in monthly_fingerprints:
            logger.warning(f"当前周期 {current_period} 数据不存在")
            return changes

        if previous_period not in monthly_fingerprints:
            logger.warning(f"上期周期 {previous_period} 数据不存在")
            return changes

        current_data = monthly_fingerprints[current_period]
        previous_data = monthly_fingerprints[previous_period]

        # 遍历所有科室
        all_depts = set(current_data.keys()) | set(previous_data.keys())

        for dept_code in all_depts:
            if dept_code not in current_data or dept_code not in previous_data:
                continue

            current_fp = current_data[dept_code]
            previous_fp = previous_data[dept_code]

            dept_type = current_fp.get("dept_type", self.get_dept_type(dept_code))

            # 1. 指纹漂移检测
            is_drift, similarity = self.detect_fingerprint_monthly_drift(
                current_fp, previous_fp
            )

            if is_drift:
                severity = self._calculate_monthly_change_severity(
                    "fingerprint_drift", similarity
                )
                changes.append(MonthlyChangeResult(
                    dept_code=dept_code,
                    dept_type=dept_type,
                    change_type="fingerprint_drift",
                    severity=severity,
                    current_period=current_period,
                    previous_period=previous_period,
                    details={
                        "similarity": round(similarity, 4),
                        "description": f"节律指纹相似度从 {previous_period} 的 {similarity:.1%} 降至 {current_period} 的 {similarity:.1%}，节律模式发生显著变化",
                    },
                    change_amount=similarity,
                ))

            # 2. 活动强度突变检测
            current_amp = current_fp.get("amplitude", 0)
            previous_amp = previous_fp.get("amplitude", 0)

            is_sudden_change, change_percent = self.detect_amplitude_monthly_sudden_change(
                current_amp, previous_amp
            )

            if is_sudden_change:
                severity = self._calculate_monthly_change_severity(
                    "amplitude_sudden_change", change_percent
                )
                direction = "上升" if change_percent > 0 else "下降"
                changes.append(MonthlyChangeResult(
                    dept_code=dept_code,
                    dept_type=dept_type,
                    change_type="amplitude_sudden_change",
                    severity=severity,
                    current_period=current_period,
                    previous_period=previous_period,
                    details={
                        "current_amplitude": round(current_amp, 2),
                        "previous_amplitude": round(previous_amp, 2),
                        "change_percent": round(change_percent, 1),
                        "description": f"活动强度较上月{direction} {abs(change_percent):.1f}%（{previous_amp:.1f} → {current_amp:.1f}），幅度变化超过阈值",
                    },
                    change_amount=change_percent,
                ))

            # 3. 活动时段扩展检测
            current_hourly = np.array(current_fp.get("hourly_distribution", [0] * 24))
            previous_hourly = np.array(previous_fp.get("hourly_distribution", [0] * 24))

            # 只有当两个向量都有数据时才检测
            if np.sum(current_hourly) > 0 and np.sum(previous_hourly) > 0:
                is_expanded, expansion_ratio = self.detect_activity_period_expansion(
                    current_hourly, previous_hourly
                )

                if is_expanded:
                    severity = self._calculate_monthly_change_severity(
                        "period_expansion", expansion_ratio
                    )
                    changes.append(MonthlyChangeResult(
                        dept_code=dept_code,
                        dept_type=dept_type,
                        change_type="period_expansion",
                        severity=severity,
                        current_period=current_period,
                        previous_period=previous_period,
                        details={
                            "expansion_ratio": round(expansion_ratio, 2),
                            "description": f"活动时段较上月扩展，新增活跃时段比例 {expansion_ratio:.1%}，原来仅部分时段活跃的科室变为全天候活跃",
                        },
                        change_amount=expansion_ratio,
                    ))

        logger.info(f"月度变化检测完成: 共发现 {len(changes)} 项变化")
        return changes

    def generate_monthly_change_report(
        self,
        changes: List[MonthlyChangeResult],
        current_period: str,
        previous_period: str,
    ) -> str:
        """生成月度变化报告

        Args:
            changes: 月度变化结果列表
            current_period: 当前周期
            previous_period: 上期周期

        Returns:
            格式化的月度变化报告
        """
        if not changes:
            return f"{current_period} 与 {previous_period} 相比未检测到显著月度变化"

        lines = [
            "=" * 60,
            f"科室月度节律变化检测报告",
            f"{previous_period} → {current_period}",
            "=" * 60,
            "",
        ]

        # 按科室分组
        grouped: Dict[str, List[MonthlyChangeResult]] = {}
        for change in changes:
            if change.dept_code not in grouped:
                grouped[change.dept_code] = []
            grouped[change.dept_code].append(change)

        # 按严重程度排序
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

        for dept_code, dept_changes in grouped.items():
            dept_type = dept_changes[0].dept_type
            lines.append(f"科室: {dept_code} ({dept_type})")
            lines.append("-" * 40)

            # 按严重程度排序
            dept_changes.sort(key=lambda x: severity_order.get(x.severity, 4))

            for change in dept_changes:
                severity_marker = {
                    "low": "[低]",
                    "medium": "[中]",
                    "high": "[高]",
                    "critical": "[严重]",
                }.get(change.severity, "")

                change_type_name = {
                    "fingerprint_drift": "指纹漂移",
                    "amplitude_sudden_change": "强度突变",
                    "period_expansion": "时段扩展",
                }.get(change.change_type, change.change_type)

                lines.append(f"  {severity_marker} {change_type_name}: {change.details['description']}")

            lines.append("")

        # 统计
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for change in changes:
            if change.severity in severity_counts:
                severity_counts[change.severity] += 1

        lines.append("-" * 40)
        lines.append("变化统计:")
        for sev, count in severity_counts.items():
            if count > 0:
                lines.append(f"  {sev}: {count} 项")
        lines.append("")
        lines.append(f"共 {len(grouped)} 个科室存在月度变化")
        lines.append("=" * 60)

        return "\n".join(lines)

    def detect_anomalies(
        self,
        aggregated_df: pd.DataFrame,
        current_fingerprints: Dict[str, Dict],
    ) -> List[AnomalyResult]:
        """检测所有异常

        Args:
            aggregated_df: 聚合后的当前数据
            current_fingerprints: 当前节律指纹（从 rhythm_analyzer 获取）

        Returns:
            异常结果列表
        """
        if not self.baselines:
            raise AnomalyDetectorError("请先调用 build_all_baselines 建立基线")

        anomalies = []

        for dept_code, fingerprint in current_fingerprints.items():
            if dept_code not in self.baselines:
                logger.warning(f"科室 {dept_code} 无基线，跳过异常检测")
                continue

            baseline = self.baselines[dept_code]
            current_peak_hour = fingerprint["peak_hour"]
            current_amplitude = fingerprint["amplitude"]

            # 1. 高峰时刻偏移检测
            phase_anomaly, phase_drift = self.detect_phase_shift(
                current_peak_hour, baseline
            )

            if phase_anomaly:
                severity = self._calculate_phase_severity(phase_drift, baseline.peak_hour_std)
                anomalies.append(AnomalyResult(
                    dept_code=dept_code,
                    dept_type=baseline.dept_type,
                    anomaly_type="phase_shift",
                    severity=severity,
                    details={
                        "current_peak_hour": round(current_peak_hour, 2),
                        "baseline_peak_hour": round(baseline.peak_hour_mean, 2),
                        "baseline_std": round(baseline.peak_hour_std, 2),
                        "description": f"高峰时刻从 {baseline.peak_hour_mean:.1f}h 偏移到 {current_peak_hour:.1f}h，偏移 {phase_drift:.1f} 小时",
                    },
                    drift_amount=phase_drift,
                ))

            # 2. 活动强度变化检测
            amp_anomaly, amp_change = self.detect_amplitude_change(
                current_amplitude, baseline
            )

            if amp_anomaly:
                severity = "medium" if abs(amp_change) < 50 else "high"
                anomalies.append(AnomalyResult(
                    dept_code=dept_code,
                    dept_type=baseline.dept_type,
                    anomaly_type="amplitude_change",
                    severity=severity,
                    details={
                        "current_amplitude": round(current_amplitude, 2),
                        "baseline_amplitude": round(baseline.amplitude_mean, 2),
                        "change_percent": round(amp_change, 1),
                        "description": f"活动强度从 {baseline.amplitude_mean:.1f} 变为 {current_amplitude:.1f}，变化 {amp_change:.1f}%",
                    },
                    drift_amount=amp_change,
                ))

            # 3. 夜间活动异常检测
            # 计算当前夜间活动占比
            dept_data = aggregated_df[aggregated_df["dept_code"] == dept_code]
            if not dept_data.empty:
                # 构建24小时向量
                hourly_vector = np.zeros(HOURS_PER_DAY)
                for _, row in dept_data.iterrows():
                    hour = int(row["hour"])
                    count = int(row["count"])
                    if 0 <= hour < HOURS_PER_DAY:
                        hourly_vector[hour] = count
                current_night_ratio = self._calculate_night_ratio(hourly_vector)

                # 检测夜间异常（假设当前为工作日）
                night_anomaly, night_drift = self.detect_night_anomaly(
                    current_night_ratio, baseline, is_holiday=False
                )

                if night_anomaly:
                    # 计算z-score用于严重程度判断
                    if baseline.night_ratio_weekday_std > 0:
                        z_score = (current_night_ratio - baseline.night_ratio_weekday_mean) / baseline.night_ratio_weekday_std
                    else:
                        z_score = 2.5  # 默认中等异常

                    severity = self._calculate_night_severity(
                        z_score, current_night_ratio,
                        baseline.night_ratio_weekday_mean if baseline.night_ratio_weekday_mean > 0 else baseline.night_ratio_mean
                    )
                    baseline_night = baseline.night_ratio_weekday_mean if baseline.night_ratio_weekday_mean > 0 else baseline.night_ratio_mean

                    anomalies.append(AnomalyResult(
                        dept_code=dept_code,
                        dept_type=baseline.dept_type,
                        anomaly_type="night_anomaly",
                        severity=severity,
                        details={
                            "current_night_ratio": round(current_night_ratio, 4),
                            "baseline_night_ratio": round(baseline_night, 4),
                            "baseline_night_ratio_weekday": round(baseline.night_ratio_weekday_mean, 4),
                            "baseline_night_ratio_holiday": round(baseline.night_ratio_holiday_mean, 4),
                            "z_score": round(z_score, 2),
                            "description": f"夜间活动占比 {current_night_ratio:.1%} 显著高于基线 {baseline_night:.1%}（z={z_score:.1f}），可能存在异常活跃",
                        },
                        drift_amount=night_drift,
                    ))

        logger.info(f"共检测到 {len(anomalies)} 个异常")
        return anomalies

    def _calculate_phase_severity(
        self,
        drift: float,
        baseline_std: float,
    ) -> str:
        """计算相位偏移严重程度"""
        if drift > 6 or (baseline_std > 0 and drift > 4 * baseline_std):
            return "critical"
        elif drift > 4 or (baseline_std > 0 and drift > 3 * baseline_std):
            return "high"
        elif drift > 2 or (baseline_std > 0 and drift > 2 * baseline_std):
            return "medium"
        else:
            return "low"

    def get_anomalous_depts(
        self,
        anomalies: List[AnomalyResult],
    ) -> Dict[str, List[AnomalyResult]]:
        """按科室分组异常结果

        Args:
            anomalies: 异常结果列表

        Returns:
            科室代码到异常列表的映射
        """
        grouped: Dict[str, List[AnomalyResult]] = {}

        for anomaly in anomalies:
            if anomaly.dept_code not in grouped:
                grouped[anomaly.dept_code] = []
            grouped[anomaly.dept_code].append(anomaly)

        return grouped

    def generate_anomaly_report(
        self,
        anomalies: List[AnomalyResult],
    ) -> str:
        """生成异常报告文本

        Args:
            anomalies: 异常结果列表

        Returns:
            格式化的异常报告
        """
        if not anomalies:
            return "未检测到节律异常"

        lines = ["=" * 60, "科室节律异常检测报告", "=" * 60, ""]

        # 按科室分组
        grouped = self.get_anomalous_depts(anomalies)

        for dept_code, dept_anomalies in grouped.items():
            dept_type = dept_anomalies[0].dept_type
            lines.append(f"科室: {dept_code} ({dept_type})")
            lines.append("-" * 40)

            for anomaly in dept_anomalies:
                severity_marker = {
                    "low": "[低]",
                    "medium": "[中]",
                    "high": "[高]",
                    "critical": "[严重]",
                }.get(anomaly.severity, "")

                lines.append(f"  {severity_marker} {anomaly.anomaly_type}: {anomaly.details['description']}")

            lines.append("")

        lines.append(f"共检测到 {len(grouped)} 个科室存在异常")
        lines.append("=" * 60)

        return "\n".join(lines)

    def save_baselines(
        self,
        output_file: Union[str, Path],
    ) -> None:
        """保存基线模型到文件

        Args:
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "baselines": {
                dept_code: baseline.to_dict()
                for dept_code, baseline in self.baselines.items()
            },
            "type_baselines": {
                dept_type: baseline.to_dict()
                for dept_type, baseline in self.type_baselines.items()
            },
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"基线模型已保存到: {output_path}")

    def load_baselines(
        self,
        input_file: Union[str, Path],
    ) -> None:
        """从文件加载基线模型

        Args:
            input_file: 输入文件路径
        """
        input_path = Path(input_file)

        if not input_path.exists():
            raise AnomalyDetectorError(f"基线文件不存在: {input_path}")

        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.baselines = {
            dept_code: BaselineModel.from_dict(baseline_data)
            for dept_code, baseline_data in data.get("baselines", {}).items()
        }

        self.type_baselines = {
            dept_type: BaselineModel.from_dict(baseline_data)
            for dept_type, baseline_data in data.get("type_baselines", {}).items()
        }

        logger.info(f"从 {input_path} 加载了 {len(self.baselines)} 个基线模型")

    def load_dept_type_mapping(
        self,
        config_file: Union[str, Path],
    ) -> Dict[str, str]:
        """从外部配置文件加载科室类型映射

        Args:
            config_file: 配置文件路径 (JSON/YAML)

        Returns:
            科室代码到科室类型的映射字典
        """
        config_path = Path(config_file)

        if not config_path.exists():
            raise AnomalyDetectorError(f"配置文件不存在: {config_path}")

        if config_path.suffix == ".json":
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        elif config_path.suffix in [".yaml", ".yml"]:
            try:
                import yaml
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f)
            except ImportError:
                raise AnomalyDetectorError("需要 pyyaml 库来读取 YAML 配置文件")
        else:
            raise AnomalyDetectorError(f"不支持的配置文件格式: {config_path.suffix}")

        if not isinstance(config, dict):
            raise AnomalyDetectorError("配置文件根对象必须是字典")

        # 支持多种格式
        if "dept_type_mapping" in config:
            mapping = config["dept_type_mapping"]
        elif "department_types" in config:
            # 另一种常见格式：{dept_type: [dept_codes]}
            mapping = {}
            for dept_type, dept_codes in config["department_types"].items():
                for code in dept_codes:
                    mapping[code] = dept_type
        else:
            mapping = config

        # 验证
        if not isinstance(mapping, dict):
            raise AnomalyDetectorError("科室类型映射必须是字典格式")

        # 更新实例的映射
        self.dept_type_mapping = mapping

        logger.info(f"从 {config_path} 加载了 {len(mapping)} 条科室类型映射")

        return mapping

    def detect_cross_type_anomalies(
        self,
        fingerprints: Dict[str, Dict],
    ) -> List["CrossTypeAnomalyResult"]:
        """检测同类型科室互比异常（同类型中表现异常的科室）

        Args:
            fingerprints: 所有科室的指纹数据

        Returns:
            同类型互比异常结果列表
        """
        from src.rhythm_analyzer import RhythmAnalyzer

        # 使用 RhythmAnalyzer 的方法计算类型统计
        analyzer = RhythmAnalyzer(dept_type_mapping=self.dept_type_mapping)

        # 计算每个类型的统计信息
        type_stats = analyzer.compute_type_statistics(fingerprints)

        # 检测离群点
        anomalies = analyzer.detect_cross_type_anomalies(fingerprints, type_stats)

        # 转换为 CrossTypeAnomalyResult
        results = []
        for a in anomalies:
            results.append(CrossTypeAnomalyResult(
                dept_code=a.dept_code,
                dept_type=a.dept_type,
                anomaly_subtype=a.anomaly_subtype,
                severity=a.severity,
                details=a.details,
                deviation=a.deviation,
            ))

        logger.info(f"同类型科室互比异常检测完成: 发现 {len(results)} 项异常")

        return results

    def generate_cross_type_report(
        self,
        anomalies: List["CrossTypeAnomalyResult"],
        type_stats: Optional[Dict[str, Dict]] = None,
    ) -> str:
        """生成同类型科室互比异常报告

        Args:
            anomalies: 异常结果列表
            type_stats: 科室类型统计信息（可选）

        Returns:
            格式化的报告文本
        """
        if not anomalies:
            return "未检测到同类型科室互比异常"

        # 如果没有提供 type_stats，从指纹中计算
        if type_stats is None:
            from src.rhythm_analyzer import RhythmAnalyzer
            analyzer = RhythmAnalyzer(dept_type_mapping=self.dept_type_mapping)
            # 尝试从已有数据重建
            type_stats = {}
            for anomaly in anomalies:
                if anomaly.dept_type not in type_stats:
                    type_stats[anomaly.dept_type] = {"dept_count": 1}
                else:
                    type_stats[anomaly.dept_type]["dept_count"] += 1

        lines = [
            "=" * 60,
            "同类型科室互比异常报告",
            "=" * 60,
            "",
        ]

        # 按科室类型分组
        grouped: Dict[str, List[CrossTypeAnomalyResult]] = {}
        for anomaly in anomalies:
            if anomaly.dept_type not in grouped:
                grouped[anomaly.dept_type] = []
            grouped[anomaly.dept_type].append(anomaly)

        # 按严重程度排序
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

        for dept_type, type_anomalies in grouped.items():
            stats = type_stats.get(dept_type, {})

            lines.append(f"科室类型: {dept_type}（共 {stats.get('dept_count', 0)} 个科室）")
            lines.append("-" * 40)

            # 该类型整体统计
            if "night_ratio_mean" in stats:
                lines.append(f"  类型均值: 高峰={stats.get('peak_hour_mean', 0):.1f}h, 强度={stats.get('amplitude_mean', 0):.1f}, 夜间占比={stats.get('night_ratio_mean', 0):.1%}")
            lines.append("")

            # 按严重程度排序
            type_anomalies.sort(key=lambda x: severity_order.get(x.severity, 4))

            for anomaly in type_anomalies:
                severity_marker = {
                    "low": "[低]",
                    "medium": "[中]",
                    "high": "[高]",
                    "critical": "[严重]",
                }.get(anomaly.severity, "")

                subtype_name = {
                    "peak_hour_outlier": "高峰时刻异常",
                    "amplitude_outlier": "活动强度异常",
                    "night_ratio_outlier": "夜间占比异常",
                }.get(anomaly.anomaly_subtype, anomaly.anomaly_subtype)

                lines.append(f"  {severity_marker} {anomaly.dept_code}: {subtype_name}")
                lines.append(f"    {anomaly.details['description']}")

            lines.append("")

        # 统计
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for anomaly in anomalies:
            if anomaly.severity in severity_counts:
                severity_counts[anomaly.severity] += 1

        lines.append("-" * 40)
        lines.append("异常统计:")
        for sev, count in severity_counts.items():
            if count > 0:
                lines.append(f"  {sev}: {count} 项")
        lines.append("")
        lines.append(f"共 {len(grouped)} 个科室类型存在异常，共 {len(anomalies)} 项异常")
        lines.append("=" * 60)

        return "\n".join(lines)


class CrossTypeAnomalyResult:
    """同类型科室互比异常结果"""

    def __init__(
        self,
        dept_code: str,
        dept_type: str,
        anomaly_subtype: str,
        severity: str,
        details: Dict,
        deviation: Optional[float] = None,
    ):
        """初始化

        Args:
            dept_code: 科室代码
            dept_type: 科室类型
            anomaly_subtype: 异常子类型 (peak_hour_outlier, amplitude_outlier, night_ratio_outlier)
            severity: 严重程度 (low, medium, high, critical)
            details: 详细描述
            deviation: 偏离值
        """
        self.dept_code = dept_code
        self.dept_type = dept_type
        self.anomaly_subtype = anomaly_subtype
        self.severity = severity
        self.details = details
        self.deviation = deviation

    def to_dict(self) -> Dict:
        result = {
            "dept_code": self.dept_code,
            "dept_type": self.dept_type,
            "anomaly_subtype": self.anomaly_subtype,
            "severity": self.severity,
            "details": self.details,
        }
        if self.deviation is not None:
            result["deviation"] = self.deviation
        return result


def detect_rhythm_anomalies(
    aggregated_df: pd.DataFrame,
    current_fingerprints: Dict[str, Dict],
    dept_type_mapping: Optional[Dict[str, str]] = None,
    baseline_months: int = 3,
    save_baseline_to: Optional[str] = None,
    load_baseline_from: Optional[str] = None,
    holidays: Optional[List[str]] = None,
) -> Tuple[List[AnomalyResult], Dict[str, BaselineModel]]:
    """便捷函数：检测节律异常

    Args:
        aggregated_df: 聚合后的数据
        current_fingerprints: 当前节律指纹
        dept_type_mapping: 科室类型映射
        baseline_months: 基线月数
        save_baseline_to: 可选，保存基线到文件
        load_baseline_from: 可选，从文件加载基线
        holidays: 节假日日期列表 (YYYY-MM-DD 格式)

    Returns:
        (异常结果列表, 基线模型字典)
    """
    detector = AnomalyDetector(
        dept_type_mapping=dept_type_mapping,
        baseline_months=baseline_months,
    )

    # 加载或构建基线
    if load_baseline_from:
        detector.load_baselines(load_baseline_from)
    else:
        detector.build_all_baselines(aggregated_df, holidays)

    # 保存基线
    if save_baseline_to:
        detector.save_baselines(save_baseline_to)

    # 检测异常
    anomalies = detector.detect_anomalies(aggregated_df, current_fingerprints)

    return anomalies, detector.baselines


def detect_cross_type_anomalies(
    fingerprints: Dict[str, Dict],
    dept_type_mapping: Optional[Dict[str, str]] = None,
) -> List[CrossTypeAnomalyResult]:
    """便捷函数：检测同类型科室互比异常

    Args:
        fingerprints: 所有科室的指纹数据
        dept_type_mapping: 科室类型映射

    Returns:
        同类型互比异常结果列表
    """
    detector = AnomalyDetector(dept_type_mapping=dept_type_mapping)
    return detector.detect_cross_type_anomalies(fingerprints)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO)

    # 测试代码
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_loader import DataLoader
    from src.rhythm_analyzer import RhythmAnalyzer

    sample_file = Path(__file__).parent.parent / "data" / "sample_his_log.csv"

    if sample_file.exists():
        print(f"使用示例数据测试: {sample_file}")

        # 加载数据
        loader = DataLoader()
        df = loader.load(str(sample_file))

        # 聚合
        analyzer = RhythmAnalyzer()
        aggregated = analyzer.aggregate_by_dept_hour(df)

        # 建立基线
        detector = AnomalyDetector()
        detector.build_all_baselines(aggregated)

        # 获取指纹
        fingerprints = analyzer.compute_all_depts_fingerprint(aggregated)

        # 检测异常
        anomalies = detector.detect_anomalies(aggregated, fingerprints)

        print(detector.generate_anomaly_report(anomalies))
    else:
        print(f"示例数据不存在: {sample_file}")
        sys.exit(1)