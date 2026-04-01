"""科室分类映射与数据路径配置"""

from pathlib import Path
from typing import Dict, List

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
OUTPUT_DIR = PROJECT_ROOT / "output"

# 默认科室类型映射（可覆盖）
DEFAULT_DEPT_TYPE_MAPPING: Dict[str, str] = {
    # 内科系
    "N01": "内科",
    "N02": "内科",
    "N03": "内科",
    "N04": "内科",
    "N05": "内科",
    # 外科系
    "S01": "外科",
    "S02": "外科",
    "S03": "外科",
    "S04": "外科",
    # ICU
    "ICU01": "ICU",
    "ICU02": "ICU",
    # 急诊
    "ER01": "急诊",
    "ER02": "急诊",
    # 门诊
    "OP01": "门诊",
    "OP02": "门诊",
    "OP03": "门诊",
}

# 科室类型分类
DEPT_TYPES: List[str] = ["内科", "外科", "ICU", "急诊", "门诊"]

# 夜间时段定义（小时）
NIGHT_START = 22  # 22:00
NIGHT_END = 6  # 06:00

# 异常检测阈值
PHASE_SHIFT_THRESHOLD_HOURS = 2.0  # 高峰时刻偏移阈值（小时）
AMPLITUDE_CHANGE_THRESHOLD = 0.3  # 活动强度突变阈值（30%）
NIGHT_RATIO_THRESHOLD_STD = 2.0  # 夜间活动占比异常阈值（标准差倍数）
COVERAGE_WARNING_THRESHOLD = 0.8  # 数据覆盖率警告阈值（80%）

# FFT 分析参数
HOURS_PER_DAY = 24

# 基线建模历史月数
BASELINE_HISTORY_MONTHS = 3  # 默认使用 3 个月历史数据

# 日志级别
LOG_LEVEL = "INFO"

# LLM 配置
LLM_API_KEY_ENV = "OPENAI_API_KEY"
LLM_BASE_URL_ENV = "OPENAI_BASE_URL"
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 2000

# CLI 配置
CLI_DEFAULT_OUTPUT_FORMAT = "html"  # html, markdown, json
CLI_DEFAULT_OUTPUT_PATH = "output/report"
