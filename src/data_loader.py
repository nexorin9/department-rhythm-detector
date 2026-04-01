"""HIS 操作日志加载模块

从 HIS 操作日志文件（CSV/JSON/Excel）加载数据，支持字段映射，
实现数据质量检查，输出规范化的 DataFrame。
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoaderError(Exception):
    """数据加载异常"""
    pass


class DataQualityError(Exception):
    """数据质量异常"""
    pass


# 默认字段映射
DEFAULT_FIELD_MAPPING = {
    "dept_code": ["科室代码", "dept_code", "department_code", "dept", "department"],
    "operation_type": ["操作类型", "operation_type", "op_type", "action"],
    "timestamp": ["操作时间", "timestamp", "操作时间戳", "datetime", "time"],
}


class DataLoader:
    """HIS 操作日志加载器"""

    def __init__(
        self,
        field_mapping: Optional[Dict[str, str]] = None,
        date_format: str = "%Y-%m-%d %H:%M:%S",
    ):
        """初始化加载器

        Args:
            field_mapping: 字段映射配置，格式为 {"dept_code": "实际字段名", ...}
            date_format: 日期时间格式
        """
        self.field_mapping = field_mapping or {}
        self.date_format = date_format
        self._validate_mapping()
        self._last_loaded_df: Optional[pd.DataFrame] = None  # 用于缓存最后加载的数据

    def _validate_mapping(self) -> None:
        """验证字段映射是否完整"""
        required_fields = ["dept_code", "operation_type", "timestamp"]
        missing = [f for f in required_fields if f not in self.field_mapping]
        if missing:
            # 使用默认值
            for f in missing:
                self.field_mapping[f] = f

    def load(
        self,
        file_path: Union[str, Path],
        file_type: Optional[str] = None,
    ) -> pd.DataFrame:
        """加载数据文件

        Args:
            file_path: 文件路径
            file_type: 文件类型（csv/json/excel），若为 None 则根据扩展名推断

        Returns:
            规范化的 DataFrame
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise DataLoaderError(f"文件不存在: {file_path}")

        # 检查文件大小
        file_size = file_path.stat().st_size
        if file_size == 0:
            raise DataLoaderError(f"文件为空: {file_path}")

        # 推断文件类型
        if file_type is None:
            suffix = file_path.suffix.lower()
            type_map = {
                ".csv": "csv",
                ".json": "json",
                ".xlsx": "excel",
                ".xls": "excel",
            }
            file_type = type_map.get(suffix)
            if file_type is None:
                raise DataLoaderError(f"不支持的文件类型: {suffix}")

        # 读取数据
        logger.info(f"正在加载文件: {file_path} (类型: {file_type})")
        try:
            if file_type == "csv":
                df = self._load_csv(file_path)
            elif file_type == "json":
                df = self._load_json(file_path)
            elif file_type == "excel":
                df = self._load_excel(file_path)
            else:
                raise DataLoaderError(f"不支持的文件类型: {file_type}")
        except DataLoaderError:
            raise
        except Exception as e:
            raise DataLoaderError(f"读取文件失败: {e}")

        # 检查空 DataFrame
        if df.empty:
            raise DataLoaderError(f"文件中没有数据: {file_path}")

        # 字段映射
        df = self._map_fields(df)

        # 数据质量检查
        self._check_quality(df)

        # 缓存数据
        self._last_loaded_df = df

        logger.info(f"成功加载 {len(df)} 条记录")

        return df

    def _load_csv(self, file_path: Path) -> pd.DataFrame:
        """加载 CSV 文件"""
        try:
            # 尝试不同编码
            for encoding in ["utf-8", "gbk", "gb2312", "gb18030"]:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    logger.debug(f"成功使用 {encoding} 编码读取 CSV")
                    return df
                except UnicodeDecodeError:
                    continue
            raise DataLoaderError(f"无法使用任何已知编码读取 CSV: {file_path}")
        except Exception as e:
            raise DataLoaderError(f"读取 CSV 文件失败: {e}")

    def _load_json(self, file_path: Path) -> pd.DataFrame:
        """加载 JSON 文件"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict):
                # 尝试找到数组字段
                for key, value in data.items():
                    if isinstance(value, list):
                        df = pd.DataFrame(value)
                        logger.debug(f"使用 JSON 字段 '{key}' 作为数据数组")
                        break
                else:
                    raise DataLoaderError("JSON 中未找到数组数据")
            else:
                raise DataLoaderError("JSON 数据格式不正确")

            return df
        except Exception as e:
            raise DataLoaderError(f"读取 JSON 文件失败: {e}")

    def _load_excel(self, file_path: Path) -> pd.DataFrame:
        """加载 Excel 文件"""
        try:
            df = pd.read_excel(file_path)
            return df
        except Exception as e:
            raise DataLoaderError(f"读取 Excel 文件失败: {e}")

    def _map_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        """字段映射：将实际字段名映射到标准字段名"""
        # 标准化字段映射
        normalized_mapping = {}

        for target_field, possible_names in DEFAULT_FIELD_MAPPING.items():
            # 先检查是否已有直接映射
            if target_field in df.columns:
                normalized_mapping[target_field] = target_field
                continue

            # 从可能的名字中找到匹配的
            for name in possible_names:
                if name in df.columns:
                    normalized_mapping[target_field] = name
                    break

        # 执行映射
        for target, source in normalized_mapping.items():
            if target != source:
                df[target] = df[source]
                logger.debug(f"字段映射: {source} -> {target}")

        # 检查必需字段
        required = ["dept_code", "operation_type", "timestamp"]
        missing = [f for f in required if f not in df.columns]
        if missing:
            raise DataQualityError(f"缺少必需字段: {missing}")

        # 解析时间戳
        df = self._parse_timestamp(df)

        return df

    def _parse_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        """解析时间戳字段"""
        try:
            df["timestamp"] = pd.to_datetime(df["timestamp"], format=self.date_format)
        except Exception:
            # 尝试自动推断格式
            try:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            except Exception as e:
                raise DataQualityError(f"时间戳解析失败: {e}")

        return df

    def _check_quality(self, df: pd.DataFrame) -> List[str]:
        """数据质量检查

        Returns:
            警告信息列表
        """
        warnings = []

        # 检查空值
        for field in ["dept_code", "operation_type", "timestamp"]:
            null_count = df[field].isnull().sum()
            if null_count > 0:
                warn_msg = f"字段 '{field}' 存在 {null_count} 个空值"
                warnings.append(warn_msg)
                logger.warning(warn_msg)

        # 检查数据类型
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            warn_msg = "时间戳字段类型不正确，已尝试转换"
            warnings.append(warn_msg)
            logger.warning(warn_msg)

        # 检查日期范围
        min_date = df["timestamp"].min()
        max_date = df["timestamp"].max()

        # 检查是否有时区信息（去除时区）
        if min_date.tz is not None:
            df["timestamp"] = df["timestamp"].dt.tz_localize(None)
            min_date = df["timestamp"].min()
            max_date = df["timestamp"].max()

        # 检查异常日期
        now = datetime.now()
        if min_date.year < 2000 or max_date > now + timedelta(days=1):
            warn_msg = f"日期范围异常: {min_date} ~ {max_date}"
            warnings.append(warn_msg)
            logger.warning(warn_msg)

        logger.info(f"数据质量检查完成: {len(warnings)} 个警告")

        return warnings

    def get_quality_report(self, df: pd.DataFrame) -> Dict:
        """生成数据质量报告

        Args:
            df: 规范化后的 DataFrame

        Returns:
            质量报告字典
        """
        report = {
            "total_records": len(df),
            "dept_count": df["dept_code"].nunique(),
            "date_range": {
                "start": df["timestamp"].min().strftime("%Y-%m-%d"),
                "end": df["timestamp"].max().strftime("%Y-%m-%d"),
            },
            "field_null_counts": {
                field: int(df[field].isnull().sum())
                for field in ["dept_code", "operation_type", "timestamp"]
            },
            "warnings": [],
        }

        # 计算每个科室的日志覆盖率
        report["dept_coverage"] = self._calculate_dept_coverage(df)

        return report

    def _calculate_dept_coverage(
        self, df: pd.DataFrame
    ) -> Dict[str, Dict[str, Union[int, float, str]]]:
        """计算每个科室的日志覆盖率

        Args:
            df: DataFrame

        Returns:
            科室覆盖率字典
        """
        # 获取日期范围
        min_date = df["timestamp"].min().date()
        max_date = df["timestamp"].max().date()
        total_days = (max_date - min_date).days + 1

        coverage = {}

        for dept in df["dept_code"].unique():
            dept_df = df[df["dept_code"] == dept]
            active_days = dept_df["timestamp"].dt.date.nunique()
            coverage_rate = active_days / total_days if total_days > 0 else 0

            coverage[dept] = {
                "active_days": int(active_days),
                "total_days": int(total_days),
                "coverage_rate": round(coverage_rate, 3),
                "warning": "数据可能不完整" if coverage_rate < 0.8 else None,
            }

        return coverage


def generate_sample_his_log(
    output_path: Union[str, Path],
    n_depts: int = 6,
    n_days: int = 90,
    include_anomalies: bool = True,
) -> None:
    """生成模拟 HIS 操作日志

    Args:
        output_path: 输出文件路径
        n_depts: 科室数量
        n_days: 天数
        include_anomalies: 是否包含注入的异常
    """
    import random

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 科室配置
    dept_configs = {
        "N01": {"type": "内科", "peak_hour": 9, "amplitude": 0.8},
        "N02": {"type": "内科", "peak_hour": 10, "amplitude": 0.7},
        "S01": {"type": "外科", "peak_hour": 8, "amplitude": 0.9},
        "ICU01": {"type": "ICU", "peak_hour": 0, "amplitude": 0.4},  # 相对平稳
        "ER01": {"type": "急诊", "peak_hour": 0, "amplitude": 0.3},  # 夜间活跃
        "OP01": {"type": "门诊", "peak_hour": 14, "amplitude": 0.6},
    }

    operation_types = [
        "病历书写",
        "医嘱开立",
        "检查申请",
        "检验报告",
        "费用查询",
        "会诊申请",
    ]

    records = []
    base_date = datetime.now() - timedelta(days=n_days)

    # 选择要生成的科室
    depts = list(dept_configs.keys())[:n_depts]

    for dept_code in depts:
        config = dept_configs[dept_code]
        peak_hour = config["peak_hour"]
        amplitude = config["amplitude"]

        for day in range(n_days):
            current_date = base_date + timedelta(days=day)

            # 每天生成 50-200 条记录
            n_records = random.randint(50, 200)

            # 工作日 vs 节假日
            is_weekend = current_date.weekday() >= 5
            if is_weekend:
                n_records = int(n_records * 0.3)  # 节假日减少

            # 注入异常：某个科室在某天夜间异常活跃
            inject_night_anomaly = (
                include_anomalies and dept_code == "ER01" and day == n_days // 2
            )

            for _ in range(n_records):
                # 生成操作时间（按正态分布集中在高峰时段）
                if inject_night_anomaly:
                    # 夜间异常：22:00 - 06:00
                    hour = random.choices(
                        list(range(22, 24)) + list(range(0, 6)),
                        weights=[1] * 2 + [1] * 6,
                    )[0]
                else:
                    # 正常分布
                    hour = int(random.gauss(peak_hour, 3))
                    hour = max(0, min(23, hour))

                minute = random.randint(0, 59)
                second = random.randint(0, 59)
                op_time = current_date.replace(
                    hour=hour, minute=minute, second=second
                )

                records.append(
                    {
                        "科室代码": dept_code,
                        "操作类型": random.choice(operation_types),
                        "操作时间": op_time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )

    # 转换为 DataFrame 并保存
    df = pd.DataFrame(records)
    df = df.sort_values("操作时间").reset_index(drop=True)

    if output_path.suffix == ".csv":
        df.to_csv(output_path, index=False, encoding="utf-8")
    elif output_path.suffix == ".json":
        df.to_json(output_path, orient="records", date_format="iso", force_ascii=False)
    elif output_path.suffix in [".xlsx", ".xls"]:
        df.to_excel(output_path, index=False)

    logger.info(f"已生成模拟数据: {output_path} ({len(df)} 条记录)")


if __name__ == "__main__":
    # 生成示例数据
    logging.basicConfig(level=logging.INFO)
    output_file = Path(__file__).parent.parent / "data" / "sample_his_log.csv"
    generate_sample_his_log(output_file, n_depts=6, n_days=90)