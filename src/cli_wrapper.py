"""CLI 包装器 - 提供命令行接口给 Node.js CLI

将 Python 分析引擎的输出转换为 CLI 友好的格式。
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np

# 设置项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import DataLoader, DataLoaderError
from src.rhythm_analyzer import RhythmAnalyzer, RhythmAnalyzerError
from src.anomaly_detector import AnomalyDetector, AnomalyDetectorError
from src.visualizer import HTMLVisualizer, VisualizerError
from src.report_generator import ReportGenerator
from config import (
    DEFAULT_DEPT_TYPE_MAPPING,
    DEPT_TYPES,
    NIGHT_START,
    NIGHT_END,
    CLI_DEFAULT_OUTPUT_FORMAT,
)

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False) -> None:
    """设置日志级别"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def load_dept_types_mapping(mapping_file: Optional[str] = None) -> Dict[str, str]:
    """加载科室类型映射"""
    if mapping_file:
        mapping_path = Path(mapping_file)
        if mapping_path.exists():
            with open(mapping_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            logger.warning(f"科室类型映射文件不存在: {mapping_file}，使用默认映射")
    return DEFAULT_DEPT_TYPE_MAPPING


def calculate_night_ratios(
    fingerprints: Dict[str, Dict]
) -> Dict[str, float]:
    """从指纹数据计算夜间活动占比

    Args:
        fingerprints: 科室指纹数据

    Returns:
        科室代码到夜间活动占比的映射
    """
    night_ratios = {}

    for dept_code, fp in fingerprints.items():
        hourly = np.array(fp.get("hourly_distribution", [0] * 24))
        total = np.sum(hourly)
        if total > 0:
            night_hours = set(range(NIGHT_START, 24)) | set(range(0, NIGHT_END))
            night_activity = sum(hourly[h] for h in night_hours if h < len(hourly))
            night_ratios[dept_code] = float(night_activity / total)
        else:
            night_ratios[dept_code] = 0.0

    return night_ratios


def _display_quality_warnings(quality_report: Dict[str, Any], logger: logging.Logger) -> None:
    """在 CLI 中显示数据质量警告

    Args:
        quality_report: 数据质量报告
        logger: 日志记录器
    """
    warnings_found = False

    # 检查科室覆盖率警告
    dept_coverage = quality_report.get("dept_coverage", {})
    low_coverage_depts = [
        (dept, info) for dept, info in dept_coverage.items()
        if info.get("warning") is not None
    ]

    if low_coverage_depts:
        warnings_found = True
        logger.warning("=" * 50)
        logger.warning("⚠️  数据质量警告 - 科室覆盖率低于 80%")
        logger.warning("=" * 50)
        for dept, info in sorted(low_coverage_depts, key=lambda x: x[1].get("coverage_rate", 1)):
            coverage_pct = info.get("coverage_rate", 0) * 100
            active_days = info.get("active_days", 0)
            total_days = info.get("total_days", 0)
            logger.warning(f"  🔴 {dept}: {coverage_pct:.1f}% ({active_days}/{total_days} 天)")
        logger.warning("")

    # 检查字段空值警告
    field_nulls = quality_report.get("field_null_counts", {})
    null_fields = [field for field, count in field_nulls.items() if count > 0]
    if null_fields:
        warnings_found = True
        logger.warning("⚠️  数据质量警告 - 存在空值字段")
        for field in null_fields:
            logger.warning(f"  🔴 {field}: {field_nulls[field]} 个空值")
        logger.warning("")

    # 整体记录警告
    total_records = quality_report.get("total_records", 0)
    dept_count = quality_report.get("dept_count", 0)
    date_range = quality_report.get("date_range", {})

    logger.info("📊 数据质量摘要:")
    logger.info(f"  记录总数: {total_records}")
    logger.info(f"  科室数量: {dept_count}")
    logger.info(f"  日期范围: {date_range.get('start', 'N/A')} ~ {date_range.get('end', 'N/A')}")

    if low_coverage_depts:
        logger.info(f"  ⚠️  低覆盖率科室: {len(low_coverage_depts)} 个")

    if warnings_found:
        logger.info("")


def run_analysis(
    input_file: str,
    output_file: str,
    output_format: str = CLI_DEFAULT_OUTPUT_FORMAT,
    baseline_months: int = 3,
    dept_types_file: Optional[str] = None,
    enable_llm: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """执行完整分析流程

    Args:
        input_file: 输入日志文件路径
        output_file: 输出报告文件路径
        output_format: 输出格式 (html/markdown/json)
        baseline_months: 基线月数
        dept_types_file: 科室类型映射文件路径
        enable_llm: 是否启用 LLM 报告
        verbose: 是否输出详细日志

    Returns:
        分析结果字典
    """
    setup_logging(verbose)

    # 加载科室类型映射
    dept_type_mapping = load_dept_types_mapping(dept_types_file)

    if verbose:
        logger.info("=" * 50)
        logger.info("科室睡眠苏醒节律异常检测")
        logger.info("=" * 50)
        logger.info(f"输入文件: {input_file}")
        logger.info(f"输出文件: {output_file}")
        logger.info(f"输出格式: {output_format}")
        logger.info(f"基线月数: {baseline_months}")
        logger.info(f"LLM 报告: {'启用' if enable_llm else '禁用'}")
        logger.info("-" * 50)

    # 1. 加载数据
    logger.info("[1/5] 加载 HIS 操作日志...")
    try:
        loader = DataLoader()
        df = loader.load(input_file)
    except Exception as e:
        logger.error(f"数据加载失败: {e}")
        raise

    # 验证数据
    if df is None or df.empty:
        raise ValueError("加载的数据为空，请检查输入文件")

    if 'timestamp' not in df.columns:
        raise ValueError("数据中缺少 'timestamp' 字段")

    if 'dept_code' not in df.columns:
        raise ValueError("数据中缺少 'dept_code' 字段")

    data_range = f"{df['timestamp'].min().strftime('%Y-%m-%d')} ~ {df['timestamp'].max().strftime('%Y-%m-%d')}"
    logger.info(f"加载完成: {len(df)} 条记录, {df['dept_code'].nunique()} 个科室, 时间范围: {data_range}")

    # 2. 聚合数据
    logger.info("[2/5] 聚合科室操作时序...")
    try:
        analyzer = RhythmAnalyzer(dept_type_mapping=dept_type_mapping)
        aggregated_df = analyzer.aggregate_by_dept_hour(df)
    except Exception as e:
        logger.error(f"数据聚合失败: {e}")
        raise

    if aggregated_df is None or aggregated_df.empty:
        raise ValueError("数据聚合结果为空，请检查数据内容")

    logger.info(f"聚合完成: {len(aggregated_df)} 条聚合记录")

    # 3. 生成节律指纹
    logger.info("[3/5] 生成科室节律指纹...")
    try:
        fingerprints = analyzer.compute_all_depts_fingerprint(aggregated_df)
    except Exception as e:
        logger.error(f"节律指纹生成失败: {e}")
        raise

    if not fingerprints:
        raise ValueError("未能生成任何科室节律指纹，请检查数据是否足够")

    logger.info(f"生成完成: {len(fingerprints)} 个科室指纹")

    # 计算夜间活动占比
    night_ratios = calculate_night_ratios(fingerprints)

    # 4. 检测异常
    logger.info("[4/5] 检测节律异常...")
    try:
        detector = AnomalyDetector(
            dept_type_mapping=dept_type_mapping,
            baseline_months=baseline_months,
        )
        detector.build_all_baselines(aggregated_df)
        anomalies = detector.detect_anomalies(aggregated_df, fingerprints)
    except Exception as e:
        logger.error(f"异常检测失败: {e}")
        raise

    logger.info(f"检测完成: {len(anomalies)} 个异常")

    # 获取科室类型统计
    type_stats = analyzer.compute_type_statistics(fingerprints)

    # 5. 生成报告
    logger.info("[5/5] 生成分析报告...")

    # 验证输出路径
    output_path = Path(output_file)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.error(f"无法创建输出目录: {e}")
        raise

    # 获取数据质量报告
    quality_report = loader.get_quality_report(df)

    # 显示数据质量警告
    if verbose:
        _display_quality_warnings(quality_report, logger)

    try:
        if output_format == 'html':
            # 生成 HTML 报告
            visualizer = HTMLVisualizer()
            visualizer.generate_html_report(
                fingerprints=fingerprints,
                anomalies=[a.to_dict() for a in anomalies],
                monthly_changes=None,  # 月度变化需要额外计算
                night_ratios=night_ratios,
                type_stats=type_stats,
                data_range=data_range,
                output_file=str(output_path),
                quality_report=quality_report,
            )
            result = {
                "success": True,
                "format": "html",
                "output": str(output_path),
                "summary": {
                    "total_records": len(df),
                    "dept_count": df['dept_code'].nunique(),
                    "anomaly_count": len(anomalies),
                    "data_range": data_range,
                }
            }

        elif output_format == 'markdown':
            # 生成 Markdown 报告
            report_gen = ReportGenerator(use_llm=enable_llm)
            report_content = report_gen.generate_report(
                anomalies=[a.to_dict() for a in anomalies],
                fingerprints=fingerprints,
                type_stats=type_stats,
                monthly_changes=None,
                data_range=data_range,
            )

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)

            result = {
                "success": True,
                "format": "markdown",
                "output": str(output_path),
                "summary": {
                    "total_records": len(df),
                    "dept_count": df['dept_code'].nunique(),
                    "anomaly_count": len(anomalies),
                    "data_range": data_range,
                }
            }

        elif output_format == 'json':
            # 输出 JSON 格式
            result = {
                "success": True,
                "format": "json",
                "output": str(output_path),
                "data_range": data_range,
                "total_records": len(df),
                "dept_count": df['dept_code'].nunique(),
                "fingerprints": fingerprints,
                "anomalies": [a.to_dict() for a in anomalies],
                "night_ratios": night_ratios,
                "type_stats": type_stats,
                "quality_report": quality_report,
            }

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

        else:
            raise ValueError(f"不支持的输出格式: {output_format}")

    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        raise

    logger.info(f"报告已保存: {output_path}")

    return result


def main():
    """CLI 主入口"""
    parser = argparse.ArgumentParser(
        description='科室睡眠苏醒节律异常检测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('--input', '-i', required=True, help='输入 HIS 操作日志文件 (CSV/JSON/Excel)')
    parser.add_argument('--output', '-o', default='output/report.html', help='输出报告路径')
    parser.add_argument('--format', '-f', choices=['html', 'markdown', 'json'], default='html', help='输出格式')
    parser.add_argument('--baseline', '-b', type=int, default=3, help='基线月数')
    parser.add_argument('--dept-types', '-d', help='科室类型映射文件 (JSON)')
    parser.add_argument('--no-llm', action='store_true', help='禁用 LLM 报告生成')
    parser.add_argument('--verbose', '-v', action='store_true', help='显示详细输出')

    args = parser.parse_args()

    try:
        result = run_analysis(
            input_file=args.input,
            output_file=args.output,
            output_format=args.format,
            baseline_months=args.baseline,
            dept_types_file=args.dept_types,
            enable_llm=not args.no_llm,
            verbose=args.verbose,
        )

        # 输出结果摘要
        if args.format == 'json':
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(f"\n{'=' * 50}")
            print("分析完成!")
            print(f"{'=' * 50}")
            print(f"报告文件: {result['output']}")
            print(f"记录总数: {result['summary']['total_records']}")
            print(f"科室数量: {result['summary']['dept_count']}")
            print(f"异常数量: {result['summary']['anomaly_count']}")
            print(f"数据范围: {result['summary']['data_range']}")

    except DataLoaderError as e:
        logger.error(f"数据加载错误: {e}")
        logger.error("请检查输入文件格式是否正确（支持 CSV/JSON/Excel）")
        logger.error("确保文件包含 '科室代码'/'dept_code'、'操作时间'/'timestamp' 等必需字段")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    except RhythmAnalyzerError as e:
        logger.error(f"节律分析错误: {e}")
        logger.error("数据处理过程中出现错误，请检查数据完整性")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    except AnomalyDetectorError as e:
        logger.error(f"异常检测错误: {e}")
        logger.error("异常检测过程中出现错误，请检查数据是否足够建立基线")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    except ValueError as e:
        logger.error(f"数据验证错误: {e}")
        logger.error("输入数据不符合要求，请检查数据格式和内容")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        logger.error(f"分析失败: {e}")
        logger.error("发生未知错误，请检查输入数据或联系开发者")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
