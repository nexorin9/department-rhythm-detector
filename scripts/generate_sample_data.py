#!/usr/bin/env python3
"""
HIS 操作日志样本数据生成脚本

用法:
    python scripts/generate_sample_data.py [--output <path>] [--days <n>] [--depts <n>]

示例:
    # 生成默认数据（6科室 x 90天，约9万条记录）
    python scripts/generate_sample_data.py

    # 生成短期测试数据（3科室 x 7天）
    python scripts/generate_sample_data.py --depts 3 --days 7 --output data/test_short.csv

    # 生成完整演示数据（6科室 x 90天，含注入异常）
    python scripts/generate_sample_data.py --output data/demo_his_log.csv
"""

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path
import sys

# 添加父目录到路径以导入项目模块
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import pandas as pd
except ImportError:
    print("错误: 需要 pandas 库。请运行: pip install pandas")
    sys.exit(1)


# 科室配置（科室代码: {类型, 正常高峰小时, 活动强度, 是否易异常}）
DEPT_CONFIGS = {
    "N01": {"name": "内科一病区", "type": "内科", "peak_hour": 9, "amplitude": 0.7, "anomaly_prone": False},
    "N02": {"name": "内科二病区", "type": "内科", "peak_hour": 10, "amplitude": 0.65, "anomaly_prone": False},
    "S01": {"name": "外科一病区", "type": "外科", "peak_hour": 11, "amplitude": 0.75, "anomaly_prone": False},
    "S02": {"name": "外科二病区", "type": "外科", "peak_hour": 14, "amplitude": 0.6, "anomaly_prone": False},
    "ICU01": {"name": "重症医学科", "type": "ICU", "peak_hour": 0, "amplitude": 0.9, "anomaly_prone": True},  # ICU 全天候
    "ER01": {"name": "急诊科", "type": "急诊", "peak_hour": 0, "amplitude": 0.85, "anomaly_prone": True},  # 急诊全天候
    "OP01": {"name": "门诊一诊区", "type": "门诊", "peak_hour": 14, "amplitude": 0.55, "anomaly_prone": False},
    "P01": {"name": "儿科病区", "type": "内科", "peak_hour": 10, "amplitude": 0.5, "anomaly_prone": False},
}

# 操作类型分布权重
OPERATION_TYPES = [
    ("病历书写", 0.20),
    ("医嘱开立", 0.25),
    ("检查申请", 0.15),
    ("检验报告", 0.15),
    ("费用查询", 0.10),
    ("会诊申请", 0.08),
    ("手术申请", 0.05),
    ("出院办理", 0.02),
]


def weighted_choice(choices):
    """根据权重选择操作类型"""
    types, weights = zip(*choices)
    return random.choice(types)


def generate_activity_hour(dept_config, hour, is_weekend, inject_anomaly=False):
    """
    根据科室配置和当前时间生成活动小时

    Args:
        dept_config: 科室配置
        hour: 当前小时（参考）
        is_weekend: 是否周末
        inject_anomaly: 是否注入异常

    Returns:
        实际活动小时
    """
    peak_hour = dept_config["peak_hour"]
    amplitude = dept_config["amplitude"]
    is_critical = dept_config["type"] in ["ICU", "急诊"]

    # ICU 和急诊：全天分布，夜间略少但仍有活动
    if is_critical:
        if is_weekend:
            # 急诊周末：晚间高峰（18-22点）
            if 18 <= hour <= 22:
                return hour + random.gauss(0, 1)
            elif 0 <= hour <= 6:
                # 夜间有小高峰
                return hour + random.gauss(0, 2)
            else:
                return hour + random.gauss(2, 3)
        else:
            # 工作日急诊：日间和夜间都有活动
            if 8 <= hour <= 18:
                return hour + random.gauss(0, 2)
            elif 22 <= hour or hour <= 6:
                return hour + random.gauss(0, 1.5)
            else:
                return hour + random.gauss(peak_hour, 3)

    # 普通科室：正常白天高峰
    if is_weekend:
        # 周末高峰后移且降低
        adjusted_peak = peak_hour + 2
        amplitude *= 0.6
    else:
        adjusted_peak = peak_hour

    if inject_anomaly and dept_config["anomaly_prone"]:
        # 注入夜间异常活跃
        if 22 <= hour or hour <= 6:
            return hour + random.gauss(0, 1)

    # 正态分布生成活动时间
    generated_hour = random.gauss(adjusted_peak, 3 * (1 - amplitude + 0.3))
    return max(0, min(23, generated_hour))


def inject_rhythm_shift(df, dept_code, day_index, total_days):
    """
    为特定科室在某天注入节律偏移异常

    Args:
        df: 已有数据 DataFrame
        dept_code: 科室代码
        day_index: 天索引
        total_days: 总天数

    Returns:
        修改后的 DataFrame
    """
    # 在中间时间点偏移高峰时刻（模拟科室作息改变）
    if day_index == total_days // 2:
        return True
    return False


def generate_sample_data(
    n_depts=6,
    n_days=90,
    include_anomalies=True,
    output_path=None,
    random_seed=42
):
    """
    生成模拟 HIS 操作日志

    Args:
        n_depts: 科室数量（默认6个）
        n_days: 天数（默认90天≈3个月）
        include_anomalies: 是否注入异常数据
        output_path: 输出路径
        random_seed: 随机种子（用于复现）

    Returns:
        pandas.DataFrame
    """
    random.seed(random_seed)

    # 选择要生成的科室（优先选择配置中的）
    dept_codes = list(DEPT_CONFIGS.keys())[:n_depts]

    # 基础日期（从当前时间往前推）
    base_date = datetime.now() - timedelta(days=n_days)

    # 存储所有记录
    all_records = []

    # 用于注入异常的科室
    anomaly_dept = "ER01" if "ER01" in dept_codes else dept_codes[0]

    # 用于注入月度节律变化的科室
    rhythm_shift_dept = "S01" if "S01" in dept_codes else dept_codes[1]

    print(f"开始生成模拟数据...")
    print(f"  科室数量: {len(dept_codes)}")
    print(f"  数据天数: {n_days}")
    print(f"  注入异常: {'是' if include_anomalies else '否'}")

    for dept_code in dept_codes:
        config = DEPT_CONFIGS[dept_code]
        dept_name = config["name"]
        is_critical = config["type"] in ["ICU", "急诊"]

        print(f"\n  处理科室: {dept_code} ({dept_name})")

        dept_records = []

        for day in range(n_days):
            current_date = base_date + timedelta(days=day)

            # 判断是否周末
            is_weekend = current_date.weekday() >= 5

            # 计算当天记录数
            if is_critical:
                # ICU/急诊：全天稳定数量
                base_records = random.randint(80, 150)
                if is_weekend:
                    base_records = int(base_records * 0.9)  # 周末略少
            else:
                # 普通科室
                base_records = random.randint(50, 120)
                if is_weekend:
                    base_records = int(base_records * 0.3)  # 周末大幅减少

            # 检查是否需要注入异常
            inject_night_anomaly = (
                include_anomalies and
                dept_code == anomaly_dept and
                day == n_days // 2  # 中间那天夜间异常
            )

            inject_rhythm_shift = (
                include_anomalies and
                dept_code == rhythm_shift_dept and
                day >= n_days * 2 // 3  # 后1/3时间节律偏移
            )

            # 注入月度剧变：某科室突然大幅增加活动
            inject_intensity_spike = (
                include_anomalies and
                dept_code == "N01" and
                day >= n_days * 3 // 4  # 最后1/4时间活动强度异常增加
            )

            # 夜间异常：增加夜间记录比例
            if inject_night_anomaly:
                # 夜间记录数增加到平时的 3 倍
                night_records = int(base_records * 0.4)
                day_records = base_records - night_records // 2
            else:
                night_records = int(base_records * 0.15) if not is_critical else int(base_records * 0.2)
                day_records = base_records - night_records

            # 生成白天记录
            for _ in range(day_records):
                hour = int(random.gauss(config["peak_hour"], 2.5))
                hour = max(7, min(20, hour))  # 白天活动集中在 7-20 点
                minute = random.randint(0, 59)
                second = random.randint(0, 59)

                op_time = current_date.replace(hour=hour, minute=minute, second=second)

                # 节律偏移：高峰时刻偏移
                if inject_rhythm_shift:
                    # 高峰从 11 点偏移到 15 点
                    hour = int(random.gauss(15, 2))
                    hour = max(7, min(20, hour))
                    op_time = current_date.replace(hour=hour, minute=minute, second=second)

                # 强度突变：活动量大幅增加
                if inject_intensity_spike:
                    # 增加 80% 活动量
                    if random.random() < 0.3:
                        minute = random.randint(0, 59)
                        second = random.randint(0, 59)
                        op_time = current_date.replace(hour=hour, minute=minute, second=second)

                dept_records.append({
                    "科室代码": dept_code,
                    "操作类型": weighted_choice(OPERATION_TYPES),
                    "操作时间": op_time.strftime("%Y-%m-%d %H:%M:%S"),
                })

            # 生成夜间记录
            if not is_critical:
                night_start = 22 if not inject_night_anomaly else 20
                for _ in range(night_records):
                    if inject_night_anomaly:
                        # 夜间异常：均匀分布在 20:00 - 06:00
                        hour = random.randint(20, 23)
                        if hour == 23:
                            minute = random.randint(0, 59)
                        else:
                            minute = random.randint(0, 59)
                    else:
                        # 正常夜间：少量记录
                        hour = random.choice([22, 23, 0, 1, 2, 3, 4, 5])
                        minute = random.randint(0, 59) if hour in [22, 23] else random.randint(0, 30)

                    second = random.randint(0, 59)
                    op_time = current_date.replace(hour=hour, minute=minute, second=second)

                    dept_records.append({
                        "科室代码": dept_code,
                        "操作类型": weighted_choice(OPERATION_TYPES),
                        "操作时间": op_time.strftime("%Y-%m-%d %H:%M:%S"),
                    })

        all_records.extend(dept_records)
        print(f"    生成记录数: {len(dept_records)}")

    # 转换为 DataFrame
    df = pd.DataFrame(all_records)

    # 按时间排序
    df = df.sort_values("操作时间").reset_index(drop=True)

    # 统计信息
    print(f"\n数据生成完成!")
    print(f"  总记录数: {len(df):,}")
    print(f"  日期范围: {df['操作时间'].min()} ~ {df['操作时间'].max()}")
    print(f"  科室数量: {df['科室代码'].nunique()}")

    # 保存
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix == ".csv":
            df.to_csv(output_path, index=False, encoding="utf-8")
        elif output_path.suffix == ".json":
            df.to_json(output_path, orient="records", date_format="iso", force_ascii=False)
        elif output_path.suffix in [".xlsx", ".xls"]:
            df.to_excel(output_path, index=False)
        else:
            # 默认 CSV
            df.to_csv(output_path.with_suffix(".csv"), index=False, encoding="utf-8")

        print(f"  输出文件: {output_path}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="生成模拟 HIS 操作日志样本数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--output", "-o",
        default="data/sample_his_log.csv",
        help="输出文件路径（默认: data/sample_his_log.csv）"
    )

    parser.add_argument(
        "--days", "-d",
        type=int,
        default=90,
        help="生成天数（默认: 90天 ≈ 3个月）"
    )

    parser.add_argument(
        "--depts", "-n",
        type=int,
        default=6,
        help="科室数量（默认: 6）"
    )

    parser.add_argument(
        "--no-anomaly",
        action="store_true",
        help="不注入异常数据（生成纯正常数据）"
    )

    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=42,
        help="随机种子（默认: 42，用于复现）"
    )

    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="静默模式（减少输出）"
    )

    args = parser.parse_args()

    # 切换到项目根目录
    project_root = Path(__file__).parent.parent
    import os
    os.chdir(project_root)

    # 生成数据
    df = generate_sample_data(
        n_depts=args.depts,
        n_days=args.days,
        include_anomalies=not args.no_anomaly,
        output_path=args.output,
        random_seed=args.seed
    )

    if not args.quiet:
        print(f"\n数据样例（前10条）:")
        print(df.head(10).to_string(index=False))

    print("\n完成!")


if __name__ == "__main__":
    main()
