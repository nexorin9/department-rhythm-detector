"""科室操作时序聚合与节律分析模块

将 HIS 操作日志按（科室代码, 日期, 小时）聚合为每日 24 小时分布向量，
按科室类型分组，实现月度/季度粒度切换，输出规范化科室-时间矩阵。
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np
from scipy import fft

from config import (
    DEFAULT_DEPT_TYPE_MAPPING,
    DEPT_TYPES,
    HOURS_PER_DAY,
)

logger = logging.getLogger(__name__)


class RhythmAnalyzerError(Exception):
    """节律分析异常"""
    pass


class TimeGranularity:
    """时间粒度枚举"""
    DAILY = "daily"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"


class RhythmAnalyzer:
    """科室操作时序聚合分析器"""

    def __init__(
        self,
        dept_type_mapping: Optional[Dict[str, str]] = None,
        granularity: str = TimeGranularity.DAILY,
    ):
        """初始化分析器

        Args:
            dept_type_mapping: 科室代码到科室类型的映射
            granularity: 时间粒度 (daily/monthly/quarterly)
        """
        self.dept_type_mapping = dept_type_mapping or DEFAULT_DEPT_TYPE_MAPPING
        self.granularity = granularity

    def set_granularity(self, granularity: str) -> None:
        """设置时间粒度

        Args:
            granularity: daily/monthly/quarterly
        """
        if granularity not in [TimeGranularity.DAILY, TimeGranularity.MONTHLY, TimeGranularity.QUARTERLY]:
            raise RhythmAnalyzerError(f"不支持的时间粒度: {granularity}")
        self.granularity = granularity

    def aggregate_by_dept_hour(
        self, df: pd.DataFrame
    ) -> pd.DataFrame:
        """按（科室, 日期, 小时）聚合操作日志

        Args:
            df: 规范化的 HIS 日志 DataFrame

        Returns:
            聚合后的 DataFrame，列为 [dept_code, date, hour, count]
        """
        if df.empty:
            raise RhythmAnalyzerError("输入数据为空")

        # 确保有时间戳和科室代码
        required_cols = ["dept_code", "timestamp"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise RhythmAnalyzerError(f"缺少必需字段: {missing}")

        # 提取日期和小时
        df = df.copy()
        df["date"] = df["timestamp"].dt.date
        df["hour"] = df["timestamp"].dt.hour

        # 按 (科室, 日期, 小时) 聚合
        aggregated = (
            df.groupby(["dept_code", "date", "hour"])
            .size()
            .reset_index(name="count")
        )

        logger.info(f"按(科室, 日期, 小时)聚合完成: {len(aggregated)} 条记录")

        return aggregated

    def build_dept_time_matrix(
        self,
        aggregated_df: pd.DataFrame,
        fill_missing: bool = True,
    ) -> pd.DataFrame:
        """构建科室-时间矩阵（每日 24 小时分布向量）

        Args:
            aggregated_df: 聚合后的 DataFrame
            fill_missing: 是否填充缺失值为 0

        Returns:
            透视表，行索引为 (dept_code, date)，列为 0-23 小时
        """
        if aggregated_df.empty:
            raise RhythmAnalyzerError("聚合数据为空")

        # 透视表：行为 (科室, 日期)，列为小时，值为操作次数
        matrix = aggregated_df.pivot_table(
            index=["dept_code", "date"],
            columns="hour",
            values="count",
            fill_value=0 if fill_missing else np.nan,
            aggfunc="sum",
        )

        # 确保所有 24 小时都存在
        all_hours = list(range(HOURS_PER_DAY))
        for hour in all_hours:
            if hour not in matrix.columns:
                matrix[hour] = 0

        # 按小时排序
        matrix = matrix.reindex(sorted(matrix.columns), axis=1)

        # 列名改为 "hour_X" 格式
        matrix.columns = [f"hour_{h}" for h in matrix.columns]

        logger.info(f"构建科室-时间矩阵完成: shape={matrix.shape}")

        return matrix

    def aggregate_by_dept_type(
        self, aggregated_df: pd.DataFrame, df: pd.DataFrame
    ) -> pd.DataFrame:
        """按科室类型分组聚合

        Args:
            aggregated_df: 聚合后的 DataFrame
            df: 原始 DataFrame（用于获取科室类型映射）

        Returns:
            按科室类型分组的聚合 DataFrame
        """
        if aggregated_df.empty:
            raise RhythmAnalyzerError("聚合数据为空")

        # 获取科室类型映射
        aggregated_df = aggregated_df.copy()
        aggregated_df["dept_type"] = aggregated_df["dept_code"].map(
            self.dept_type_mapping
        )

        # 未映射的科室标记为"未知"
        aggregated_df["dept_type"] = aggregated_df["dept_type"].fillna("未知")

        # 按 (科室类型, 日期, 小时) 聚合
        type_aggregated = (
            aggregated_df.groupby(["dept_type", "date", "hour"])
            .agg({"count": "sum"})
            .reset_index()
        )

        logger.info(f"按科室类型聚合完成: {len(type_aggregated)} 条记录")

        return type_aggregated

    def switch_granularity(
        self,
        aggregated_df: pd.DataFrame,
        target_granularity: str,
    ) -> pd.DataFrame:
        """切换时间粒度（月度/季度）

        Args:
            aggregated_df: 原始聚合 DataFrame
            target_granularity: 目标粒度

        Returns:
            按目标粒度聚合的 DataFrame
        """
        if aggregated_df.empty:
            return aggregated_df

        aggregated_df = aggregated_df.copy()

        # 确保有 date 列
        if "date" not in aggregated_df.columns:
            raise RhythmAnalyzerError("聚合数据中缺少 date 字段")

        # 根据粒度添加时间周期标识
        if target_granularity == TimeGranularity.MONTHLY:
            aggregated_df["period"] = pd.to_datetime(aggregated_df["date"]).dt.to_period("M")
        elif target_granularity == TimeGranularity.QUARTERLY:
            aggregated_df["period"] = pd.to_datetime(aggregated_df["date"]).dt.to_period("Q")
        else:
            # 日粒度不需要转换
            aggregated_df["period"] = aggregated_df["date"]
            return aggregated_df

        # 按周期重新聚合
        if "hour" in aggregated_df.columns:
            period_aggregated = (
                aggregated_df.groupby(["dept_code", "period", "hour"])
                .agg({"count": "sum"})
                .reset_index()
            )
        else:
            period_aggregated = (
                aggregated_df.groupby(["dept_code", "period"])
                .agg({"count": "sum"})
                .reset_index()
            )

        logger.info(f"粒度切换到 {target_granularity} 完成: {len(period_aggregated)} 条记录")

        return period_aggregated

    def compute_daily_rhythm_vector(
        self,
        dept_df: pd.DataFrame,
    ) -> np.ndarray:
        """计算单个科室的每日 24 小时活动向量

        Args:
            dept_df: 单个科室某日的聚合数据 (hour, count)

        Returns:
            24 元素 numpy 数组，表示每小时活动强度
        """
        if dept_df is None or dept_df.empty:
            logger.warning("输入的科室数据为空，返回零向量")
            return np.zeros(HOURS_PER_DAY)

        vector = np.zeros(HOURS_PER_DAY)

        for _, row in dept_df.iterrows():
            try:
                hour = int(row["hour"])
                count = int(row["count"])
                if 0 <= hour < HOURS_PER_DAY:
                    vector[hour] = count
            except (ValueError, TypeError) as e:
                logger.warning(f"处理行数据时出错，跳过: {e}")
                continue

        # 归一化（L2 norm）
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector

    def compute_dept_rhythm_profile(
        self,
        aggregated_df: pd.DataFrame,
        dept_code: str,
    ) -> Dict[str, Union[np.ndarray, pd.Series, float]]:
        """计算单个科室的完整节律画像

        Args:
            aggregated_df: 聚合后的 DataFrame
            dept_code: 科室代码

        Returns:
            包含以下字段的字典:
            - daily_vectors: 每日 24 小时向量 (n_days, 24)
            - mean_vector: 平均节律向量 (24,)
            - std_vector: 标准差向量 (24,)
            - total_activity: 总活动次数
            - active_days: 活跃天数
        """
        dept_data = aggregated_df[aggregated_df["dept_code"] == dept_code]

        if dept_data.empty:
            raise RhythmAnalyzerError(f"科室 {dept_code} 无数据")

        dates = dept_data["date"].unique()

        daily_vectors = []
        for date in dates:
            day_data = dept_data[dept_data["date"] == date]
            vector = self.compute_daily_rhythm_vector(day_data)
            daily_vectors.append(vector)

        daily_vectors = np.array(daily_vectors)
        mean_vector = np.mean(daily_vectors, axis=0)
        std_vector = np.std(daily_vectors, axis=0)
        total_activity = dept_data["count"].sum()
        active_days = len(dates)

        return {
            "dept_code": dept_code,
            "daily_vectors": daily_vectors,
            "mean_vector": mean_vector,
            "std_vector": std_vector,
            "total_activity": int(total_activity),
            "active_days": int(active_days),
        }

    def build_all_depts_time_matrix(
        self,
        df: pd.DataFrame,
        fill_missing: bool = True,
    ) -> pd.DataFrame:
        """构建所有科室的时间矩阵（主入口）

        Args:
            df: 规范化的 HIS 日志 DataFrame
            fill_missing: 是否填充缺失值为 0

        Returns:
            科室-时间矩阵 DataFrame
        """
        # 1. 按 (科室, 日期, 小时) 聚合
        aggregated = self.aggregate_by_dept_hour(df)

        # 2. 根据粒度切换
        if self.granularity != TimeGranularity.DAILY:
            aggregated = self.switch_granularity(aggregated, self.granularity)

        # 3. 构建科室-时间矩阵
        if self.granularity == TimeGranularity.DAILY:
            matrix = self.build_dept_time_matrix(aggregated, fill_missing)
        else:
            # 月度/季度粒度：行为 (科室, period)，列为 0-23 小时
            aggregated = aggregated.copy()
            aggregated["date"] = aggregated["period"].astype(str)
            matrix = self.build_dept_time_matrix(aggregated, fill_missing)

        return matrix

    def get_dept_type(self, dept_code: str) -> str:
        """获取科室类型

        Args:
            dept_code: 科室代码

        Returns:
            科室类型名称
        """
        return self.dept_type_mapping.get(dept_code, "未知")

    def list_depts_by_type(self) -> Dict[str, List[str]]:
        """按类型列出所有科室

        Returns:
            科室类型到科室代码列表的映射
        """
        result: Dict[str, List[str]] = {dept_type: [] for dept_type in DEPT_TYPES}
        result["未知"] = []

        for dept_code, dept_type in self.dept_type_mapping.items():
            if dept_type in result:
                result[dept_type].append(dept_code)
            else:
                result["未知"].append(dept_code)

        return result

    def load_dept_type_mapping(self, config_file: Union[str, Path]) -> Dict[str, str]:
        """从外部配置文件加载科室类型映射

        Args:
            config_file: 配置文件路径 (JSON/YAML)

        Returns:
            科室代码到科室类型的映射字典
        """
        config_path = Path(config_file)

        if not config_path.exists():
            raise RhythmAnalyzerError(f"配置文件不存在: {config_path}")

        if config_path.suffix == ".json":
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        elif config_path.suffix in [".yaml", ".yml"]:
            try:
                import yaml
                with open(config_path, "r", encoding="utf-8") as f:
                    config = yaml.safe_load(f)
            except ImportError:
                raise RhythmAnalyzerError("需要 pyyaml 库来读取 YAML 配置文件")
        else:
            raise RhythmAnalyzerError(f"不支持的配置文件格式: {config_path.suffix}")

        if not isinstance(config, dict):
            raise RhythmAnalyzerError("配置文件根对象必须是字典")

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

        # 验证并更新当前映射
        if not isinstance(mapping, dict):
            raise RhythmAnalyzerError("科室类型映射必须是字典格式")

        # 更新实例的映射
        self.dept_type_mapping = mapping

        logger.info(f"从 {config_path} 加载了 {len(mapping)} 条科室类型映射")

        return mapping

    def get_depts_of_type(self, dept_type: str) -> List[str]:
        """获取指定类型的所有科室

        Args:
            dept_type: 科室类型

        Returns:
            科室代码列表
        """
        return [
            dept_code
            for dept_code, dtype in self.dept_type_mapping.items()
            if dtype == dept_type
        ]

    def compute_type_statistics(
        self,
        fingerprints: Dict[str, Dict],
    ) -> Dict[str, Dict]:
        """计算每个科室类型的统计信息

        Args:
            fingerprints: 所有科室的指纹数据

        Returns:
            科室类型到统计信息的映射
        """
        type_groups: Dict[str, List[Dict]] = {}

        for dept_code, fp in fingerprints.items():
            dept_type = fp.get("dept_type", self.get_dept_type(dept_code))
            if dept_type not in type_groups:
                type_groups[dept_type] = []
            type_groups[dept_type].append(fp)

        type_stats: Dict[str, Dict] = {}

        for dept_type, fps in type_groups.items():
            if not fps:
                continue

            # 计算该类型内各科室的统计量
            peak_hours = [fp["peak_hour"] for fp in fps]
            amplitudes = [fp["amplitude"] for fp in fps]

            # 夜间活动占比
            night_ratios = []
            for fp in fps:
                hourly = np.array(fp.get("hourly_distribution", [0] * 24))
                total = np.sum(hourly)
                if total > 0:
                    night_hours = set(range(22, 24)) | set(range(0, 6))
                    night_activity = sum(hourly[h] for h in night_hours if h < len(hourly))
                    night_ratios.append(night_activity / total)
                else:
                    night_ratios.append(0.0)

            type_stats[dept_type] = {
                "dept_count": len(fps),
                "dept_codes": [fp["dept_code"] for fp in fps],
                "peak_hour_mean": float(np.mean(peak_hours)),
                "peak_hour_std": float(np.std(peak_hours)),
                "peak_hour_min": float(np.min(peak_hours)),
                "peak_hour_max": float(np.max(peak_hours)),
                "amplitude_mean": float(np.mean(amplitudes)),
                "amplitude_std": float(np.std(amplitudes)),
                "amplitude_min": float(np.min(amplitudes)),
                "amplitude_max": float(np.max(amplitudes)),
                "night_ratio_mean": float(np.mean(night_ratios)),
                "night_ratio_std": float(np.std(night_ratios)) if len(night_ratios) > 1 else 0.0,
            }

        logger.info(f"计算了 {len(type_stats)} 个科室类型的统计信息")

        return type_stats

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

    def detect_cross_type_anomalies(
        self,
        fingerprints: Dict[str, Dict],
        type_stats: Dict[str, Dict],
    ) -> List[CrossTypeAnomalyResult]:
        """检测同类型科室互比异常（同类型中表现异常的科室）

        Args:
            fingerprints: 所有科室的指纹数据
            type_stats: 科室类型统计信息

        Returns:
            同类型互比异常结果列表
        """
        anomalies: List[RhythmAnalyzer.CrossTypeAnomalyResult] = []

        for dept_code, fp in fingerprints.items():
            dept_type = fp.get("dept_type", self.get_dept_type(dept_code))

            if dept_type not in type_stats:
                continue

            stats = type_stats[dept_type]

            # 该类型只有1个科室时，无法互比
            if stats["dept_count"] < 2:
                continue

            # 1. 检测高峰时刻异常（该类型中的离群点）
            peak_hour = fp["peak_hour"]
            peak_mean = stats["peak_hour_mean"]
            peak_std = stats["peak_hour_std"]

            if peak_std > 0:
                # 计算与类型均值的偏差（以标准差为单位）
                # 由于是循环数据，需要考虑角度差异
                hour_diff = abs(self._hour_difference(peak_hour, peak_mean))
                z_score = hour_diff / peak_std

                if z_score > 2.0:
                    # 判断是早偏移还是晚偏移
                    diff = self._hour_difference(peak_hour, peak_mean)
                    direction = "早" if diff < 0 else "晚"
                    severity = self._calc_cross_type_severity(z_score)

                    anomalies.append(RhythmAnalyzer.CrossTypeAnomalyResult(
                        dept_code=dept_code,
                        dept_type=dept_type,
                        anomaly_subtype="peak_hour_outlier",
                        severity=severity,
                        details={
                            "current_peak_hour": round(peak_hour, 2),
                            "type_mean_peak_hour": round(peak_mean, 2),
                            "type_std_peak_hour": round(peak_std, 2),
                            "z_score": round(z_score, 2),
                            "description": f"高峰时刻 {peak_hour:.1f}h 与同类型均值 {peak_mean:.1f}h 偏差 {hour_diff:.1f}h（{direction}偏移），在同类型科室中表现异常",
                        },
                        deviation=hour_diff,
                    ))

            # 2. 检测活动强度异常
            amplitude = fp["amplitude"]
            amp_mean = stats["amplitude_mean"]
            amp_std = stats["amplitude_std"]

            if amp_std > 0:
                amp_z_score = abs(amplitude - amp_mean) / amp_std

                if amp_z_score > 2.0:
                    direction = "高于" if amplitude > amp_mean else "低于"
                    severity = self._calc_cross_type_severity(amp_z_score)

                    anomalies.append(RhythmAnalyzer.CrossTypeAnomalyResult(
                        dept_code=dept_code,
                        dept_type=dept_type,
                        anomaly_subtype="amplitude_outlier",
                        severity=severity,
                        details={
                            "current_amplitude": round(amplitude, 2),
                            "type_mean_amplitude": round(amp_mean, 2),
                            "type_std_amplitude": round(amp_std, 2),
                            "z_score": round(amp_z_score, 2),
                            "description": f"活动强度 {amplitude:.1f} {direction}同类型均值 {amp_mean:.1f}，偏差 {amp_z_score:.1f}σ，在同类型科室中表现异常",
                        },
                        deviation=(amplitude - amp_mean) / amp_mean * 100 if amp_mean > 0 else 0,
                    ))

            # 3. 检测夜间活动占比异常
            hourly = np.array(fp.get("hourly_distribution", [0] * 24))
            total = np.sum(hourly)
            if total > 0:
                night_hours = set(range(22, 24)) | set(range(0, 6))
                night_activity = sum(hourly[h] for h in night_hours if h < len(hourly))
                night_ratio = night_activity / total
            else:
                night_ratio = 0.0

            night_mean = stats["night_ratio_mean"]
            night_std = stats["night_ratio_std"]

            if night_std > 0:
                night_z_score = abs(night_ratio - night_mean) / night_std

                if night_z_score > 2.0:
                    direction = "高于" if night_ratio > night_mean else "低于"
                    severity = self._calc_cross_type_severity(night_z_score)

                    anomalies.append(RhythmAnalyzer.CrossTypeAnomalyResult(
                        dept_code=dept_code,
                        dept_type=dept_type,
                        anomaly_subtype="night_ratio_outlier",
                        severity=severity,
                        details={
                            "current_night_ratio": round(night_ratio, 4),
                            "type_mean_night_ratio": round(night_mean, 4),
                            "type_std_night_ratio": round(night_std, 4),
                            "z_score": round(night_z_score, 2),
                            "description": f"夜间活动占比 {night_ratio:.1%} {direction}同类型均值 {night_mean:.1%}，偏差 {night_z_score:.1f}σ，在同类型科室中表现异常",
                        },
                        deviation=(night_ratio - night_mean) / night_mean * 100 if night_mean > 0 else 0,
                    ))

        logger.info(f"同类型科室互比异常检测完成: 发现 {len(anomalies)} 项异常")

        return anomalies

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

    def _calc_cross_type_severity(self, z_score: float) -> str:
        """根据 z-score 计算严重程度

        Args:
            z_score: 标准差倍数

        Returns:
            严重程度 (low, medium, high, critical)
        """
        if z_score > 4:
            return "critical"
        elif z_score > 3:
            return "high"
        elif z_score > 2:
            return "medium"
        return "low"

    def generate_cross_type_report(
        self,
        anomalies: List[CrossTypeAnomalyResult],
        type_stats: Dict[str, Dict],
    ) -> str:
        """生成同类型科室互比异常报告

        Args:
            anomalies: 异常结果列表
            type_stats: 科室类型统计信息

        Returns:
            格式化的报告文本
        """
        if not anomalies:
            return "未检测到同类型科室互比异常"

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

    def fft_frequency_analysis(
        self,
        hourly_vector: np.ndarray,
        sampling_rate: int = 1,
    ) -> Dict[str, Union[np.ndarray, np.ndarray]]:
        """FFT 频率分析

        Args:
            hourly_vector: 24 小时活动向量
            sampling_rate: 采样率（每小时 1 个采样点）

        Returns:
            包含 frequencies 和 amplitudes 的字典
        """
        try:
            n = len(hourly_vector)
            if n == 0:
                logger.warning("输入向量为空，返回默认值")
                return {"frequencies": np.array([]), "amplitudes": np.array([])}

            # 去除直流分量（均值）
            vector_centered = hourly_vector - np.mean(hourly_vector)

            # 执行 FFT
            fft_result = fft.fft(vector_centered)
            amplitudes = np.abs(fft_result)
            frequencies = fft.fftfreq(n, d=1 / sampling_rate)

            # 只取正频率部分
            positive_freq_mask = frequencies > 0
            frequencies = frequencies[positive_freq_mask]
            amplitudes = amplitudes[positive_freq_mask]

            return {
                "frequencies": frequencies,
                "amplitudes": amplitudes,
            }
        except Exception as e:
            logger.error(f"FFT 分析失败: {e}")
            return {"frequencies": np.array([]), "amplitudes": np.array([])}

    def extract_24h_phase_and_amplitude(
        self,
        hourly_vector: np.ndarray,
    ) -> Dict[str, float]:
        """从 24 小时向量中提取主周期相位（高峰时刻）和振幅（活动强度）

        Args:
            hourly_vector: 24 小时活动向量（归一化前）

        Returns:
            包含 peak_hour（高峰时刻 0-23）和 amplitude（活动强度）的字典
        """
        try:
            # 检查输入
            if hourly_vector is None or len(hourly_vector) == 0:
                logger.warning("输入向量为空，返回默认值")
                return {"peak_hour": 12.0, "amplitude": 0.0}

            # 去除直流分量
            vector_centered = hourly_vector - np.mean(hourly_vector)

            # FFT 分析
            fft_result = fft.fft(vector_centered)
            n = len(vector_centered)

            # 频率对应的周期：k * fs/n = fs/period => period = n/k
            # 对于 24 小时周期，k = 1（即 1 cycle per day）
            # 基频 = 1/24 cycles per sample
            # 在 FFT 结果中，索引 k 对应的频率 = k/n

            # 计算每个频率对应的周期（以小时为单位）
            frequencies = fft.fftfreq(n, d=1.0)  # d=1小时

            # 找到 24 小时周期对应的频率索引
            # 24 小时周期对应频率 = 1/24 ≈ 0.04167
            target_period = 24.0
            target_freq = 1.0 / target_period

            # 找最接近的频率索引
            freq_indices = np.where(frequencies > 0)[0]
            if len(freq_indices) == 0:
                # 无正频率，返回默认值
                peak_idx = np.argmax(hourly_vector)
                return {
                    "peak_hour": float(peak_idx),
                    "amplitude": float(np.max(hourly_vector)),
                }

            # 计算每个正频率与目标频率的距离
            freqs_positive = frequencies[freq_indices]
            distance = np.abs(freqs_positive - target_freq)
            closest_idx_in_positive = np.argmin(distance)
            k = freq_indices[closest_idx_in_positive]

            # 计算相位：FFT 结果的相位角
            phase_rad = np.angle(fft_result[k])
            # 转换为小时（0-24）
            peak_hour = (-phase_rad / (2 * np.pi) * 24) % 24

            # 计算振幅（归一化）
            amplitude = np.abs(fft_result[k]) / n
            # 振幅缩放到合理范围（相对于最大值）
            max_amplitude = np.max(np.abs(fft_result)[:n // 2])
            if max_amplitude > 0:
                amplitude_normalized = amplitude / max_amplitude * 100
            else:
                amplitude_normalized = 0

            return {
                "peak_hour": float(peak_hour),
                "amplitude": float(amplitude_normalized),
            }
        except Exception as e:
            logger.error(f"相位和振幅提取失败: {e}")
            return {"peak_hour": 12.0, "amplitude": 0.0}

    def generate_24h_fingerprint_polar(
        self,
        hourly_vector: np.ndarray,
    ) -> Dict[str, List[float]]:
        """生成 Polar Chart 格式的 24 小时指纹数据

        Args:
            hourly_vector: 24 小时活动向量

        Returns:
            适合 ECharts polar chart 的数据格式
        """
        # 归一化向量
        vector_normalized = hourly_vector.copy()
        max_val = np.max(vector_normalized)
        if max_val > 0:
            vector_normalized = vector_normalized / max_val

        # 转换为极坐标格式（小时 + 归一化值）
        hours = list(range(24))
        values = [float(v) for v in vector_normalized]

        return {
            "hours": hours,
            "values": values,
        }

    def generate_radar_chart_data(
        self,
        hourly_vector: np.ndarray,
        indicator_names: Optional[List[str]] = None,
    ) -> Dict[str, Union[List[Dict[str, float]], List[str]]]:
        """生成 Radar Chart 格式的指纹数据

        Args:
            hourly_vector: 24 小时活动向量
            indicator_names: 指示器名称列表，默认 0-23

        Returns:
            适合 ECharts radar chart 的数据格式
        """
        # 归一化
        vector_normalized = hourly_vector.copy()
        max_val = np.max(vector_normalized)
        if max_val > 0:
            vector_normalized = vector_normalized / max_val

        if indicator_names is None:
            indicator_names = [f"{h}:00" for h in range(24)]

        indicators = [
            {"name": name, "max": 1.0}
            for name in indicator_names
        ]

        values = [float(v) for v in vector_normalized]

        return {
            "indicators": indicators,
            "values": values,
        }

    def compute_dept_fingerprint(
        self,
        aggregated_df: pd.DataFrame,
        dept_code: str,
    ) -> Dict[str, Union[str, float, Dict, List]]:
        """计算单个科室的完整节律指纹

        Args:
            aggregated_df: 聚合后的 DataFrame
            dept_code: 科室代码

        Returns:
            包含以下字段的字典:
            - dept_code: 科室代码
            - dept_type: 科室类型
            - peak_hour: 高峰时刻（24 小时制，小数）
            - amplitude: 活动强度（0-100）
            - fingerprint_polar: Polar chart 数据
            - fingerprint_radar: Radar chart 数据
            - hourly_distribution: 每小时原始活动量
        """
        try:
            dept_data = aggregated_df[aggregated_df["dept_code"] == dept_code]

            if dept_data.empty:
                raise RhythmAnalyzerError(f"科室 {dept_code} 无数据")

            # 计算每日 24 小时向量
            dates = dept_data["date"].unique()

            if len(dates) == 0:
                raise RhythmAnalyzerError(f"科室 {dept_code} 无有效日期数据")

            # 累加所有天的活动量得到总体分布
            hourly_distribution = np.zeros(HOURS_PER_DAY)
            for date in dates:
                day_data = dept_data[dept_data["date"] == date]
                for _, row in day_data.iterrows():
                    try:
                        hour = int(row["hour"])
                        count = int(row["count"])
                        if 0 <= hour < HOURS_PER_DAY:
                            hourly_distribution[hour] += count
                    except (ValueError, TypeError) as e:
                        logger.warning(f"处理行数据时出错，跳过: {e}")
                        continue

            # 提取相位和振幅
            phase_amplitude = self.extract_24h_phase_and_amplitude(hourly_distribution)

            # 生成指纹数据
            fingerprint_polar = self.generate_24h_fingerprint_polar(hourly_distribution)
            fingerprint_radar = self.generate_radar_chart_data(hourly_distribution)

            return {
                "dept_code": dept_code,
                "dept_type": self.get_dept_type(dept_code),
                "peak_hour": phase_amplitude["peak_hour"],
                "amplitude": phase_amplitude["amplitude"],
                "fingerprint_polar": fingerprint_polar,
                "fingerprint_radar": fingerprint_radar,
                "hourly_distribution": [int(v) for v in hourly_distribution],
            }
        except RhythmAnalyzerError:
            raise
        except Exception as e:
            logger.error(f"计算科室 {dept_code} 指纹时出错: {e}")
            raise RhythmAnalyzerError(f"计算科室 {dept_code} 指纹失败: {e}")

    def compute_all_depts_fingerprint(
        self,
        aggregated_df: pd.DataFrame,
    ) -> Dict[str, Dict]:
        """计算所有科室的节律指纹

        Args:
            aggregated_df: 聚合后的 DataFrame

        Returns:
            科室代码到指纹数据的映射
        """
        dept_codes = aggregated_df["dept_code"].unique()
        fingerprints = {}

        for dept_code in dept_codes:
            try:
                fingerprint = self.compute_dept_fingerprint(aggregated_df, dept_code)
                fingerprints[dept_code] = fingerprint
                logger.debug(f"科室 {dept_code} 指纹计算完成: peak={fingerprint['peak_hour']:.2f}h")
            except RhythmAnalyzerError as e:
                logger.warning(f"科室 {dept_code} 指纹计算失败: {e}")

        logger.info(f"共计算 {len(fingerprints)} 个科室的指纹")
        return fingerprints

    def save_fingerprint_json(
        self,
        fingerprints: Dict[str, Dict],
        output_file: Union[str, Path],
    ) -> None:
        """保存指纹数据到 JSON 文件

        Args:
            fingerprints: 指纹数据字典
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 转换为 JSON 可序列化格式
        serializable = {}
        for dept_code, fp in fingerprints.items():
            serializable[dept_code] = {
                "dept_code": fp["dept_code"],
                "dept_type": fp["dept_type"],
                "peak_hour": fp["peak_hour"],
                "amplitude": fp["amplitude"],
                "fingerprint_polar": fp["fingerprint_polar"],
                "fingerprint_radar": fp["fingerprint_radar"],
                "hourly_distribution": fp["hourly_distribution"],
            }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)

        logger.info(f"指纹数据已保存到: {output_path}")


def create_rhythm_matrix(
    input_file: str,
    output_file: Optional[str] = None,
    dept_type_mapping: Optional[Dict[str, str]] = None,
    granularity: str = TimeGranularity.DAILY,
) -> pd.DataFrame:
    """便捷函数：从文件创建科室时间矩阵

    Args:
        input_file: 输入 CSV/JSON/Excel 文件路径
        output_file: 可选，输出 CSV 路径
        dept_type_mapping: 科室类型映射
        granularity: 时间粒度

    Returns:
        科室-时间矩阵 DataFrame
    """
    from src.data_loader import DataLoader

    # 加载数据
    loader = DataLoader()
    df = loader.load(input_file)

    # 聚合分析
    analyzer = RhythmAnalyzer(
        dept_type_mapping=dept_type_mapping,
        granularity=granularity,
    )
    matrix = analyzer.build_all_depts_time_matrix(df)

    # 保存
    if output_file:
        matrix.to_csv(output_file)
        logger.info(f"矩阵已保存到: {output_file}")

    return matrix


if __name__ == "__main__":
    # 测试代码
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO)

    # 使用示例数据测试
    sample_file = Path(__file__).parent.parent / "data" / "sample_his_log.csv"

    if sample_file.exists():
        print(f"使用示例数据测试: {sample_file}")
        matrix = create_rhythm_matrix(str(sample_file))
        print(f"矩阵形状: {matrix.shape}")
        print(f"矩阵前5行:\n{matrix.head()}")
    else:
        print(f"示例数据不存在: {sample_file}")
        sys.exit(1)