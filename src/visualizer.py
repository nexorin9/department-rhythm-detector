"""科室节律异常可视化模块

生成 HTML 可视化报告页面，包含：
- 科室 24 小时指纹 polar chart
- 全院各科室夜间活动占比柱状图
- 月度节律变化热力图
- 异常科室告警列表
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

import numpy as np

from config import (
    PROJECT_ROOT,
    DEPT_TYPES,
    NIGHT_START,
    NIGHT_END,
    HOURS_PER_DAY,
)

logger = logging.getLogger(__name__)


class VisualizerError(Exception):
    """可视化异常"""
    pass


# ECharts CDN 地址
ECHARTS_CDN = "https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"


class HTMLVisualizer:
    """HTML 可视化报告生成器"""

    def __init__(
        self,
        title: str = "科室睡眠苏醒节律异常检测报告",
    ):
        """初始化可视化器

        Args:
            title: 报告标题
        """
        self.title = title
        self.report_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def generate_html_report(
        self,
        fingerprints: Dict[str, Dict],
        anomalies: List[Dict],
        monthly_changes: Optional[List[Dict]] = None,
        night_ratios: Optional[Dict[str, float]] = None,
        type_stats: Optional[Dict[str, Dict]] = None,
        data_range: Optional[str] = None,
        output_file: Optional[Union[str, Path]] = None,
        quality_report: Optional[Dict[str, Any]] = None,
    ) -> str:
        """生成完整的 HTML 报告

        Args:
            fingerprints: 科室指纹数据
            anomalies: 异常结果列表
            monthly_changes: 月度变化结果列表
            night_ratios: 科室夜间活动占比字典
            type_stats: 科室类型统计信息
            data_range: 数据时间范围
            output_file: 可选，输出文件路径
            quality_report: 数据质量报告（含覆盖率信息）

        Returns:
            HTML 报告内容
        """
        try:
            # 准备各类图表数据
            polar_data = self._prepare_polar_chart_data(fingerprints)
            bar_data = self._prepare_night_ratio_bar_data(night_ratios or {}, fingerprints)
            heatmap_data = self._prepare_monthly_heatmap_data(monthly_changes or [])
            alert_data = self._prepare_alert_list_data(anomalies)
            quality_data = self._prepare_quality_summary_data(quality_report)

            # 构建 HTML
            html = self._build_html(
                polar_data=polar_data,
                bar_data=bar_data,
                heatmap_data=heatmap_data,
                alert_data=alert_data,
                type_stats=type_stats or {},
                data_range=data_range,
                quality_data=quality_data,
            )

            # 保存到文件
            if output_file:
                output_path = Path(output_file)
                try:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(output_path, "w", encoding="utf-8") as f:
                        f.write(html)
                    logger.info(f"HTML 报告已保存到: {output_path}")
                except OSError as e:
                    logger.error(f"无法写入 HTML 报告: {e}")
                    raise VisualizerError(f"无法写入 HTML 报告: {e}")

            return html
        except VisualizerError:
            raise
        except Exception as e:
            logger.error(f"HTML 报告生成失败: {e}")
            raise VisualizerError(f"HTML 报告生成失败: {e}")

    def _prepare_polar_chart_data(
        self,
        fingerprints: Dict[str, Dict],
    ) -> List[Dict[str, Any]]:
        """准备 Polar Chart 数据

        Args:
            fingerprints: 科室指纹数据

        Returns:
            ECharts polar chart series 数据
        """
        if not fingerprints:
            logger.warning("指纹数据为空，返回空图表数据")
            return []

        series_data = []

        # 颜色映射
        colors = [
            "#5470c6", "#91cc75", "#fac858", "#ee6666", "#73c0de",
            "#3ba272", "#fc8452", "#9a60b4", "#ea7ccc", "#48b8d0",
        ]

        for idx, (dept_code, fp) in enumerate(fingerprints.items()):
            try:
                hourly = fp.get("hourly_distribution", [0] * 24)
                if not hourly or len(hourly) == 0:
                    hourly = [0] * 24
                # 归一化
                max_val = max(hourly) if max(hourly) > 0 else 1
                normalized = [v / max_val * 100 for v in hourly]

                series_data.append({
                    "name": f"{dept_code} ({fp.get('dept_type', '未知')})",
                    "type": "radar",
                    "symbol": "none",
                    "data": [{
                        "value": normalized,
                        "name": f"{dept_code} ({fp.get('dept_type', '未知')})",
                    }],
                    "itemStyle": {"color": colors[idx % len(colors)]},
                    "lineStyle": {"color": colors[idx % len(colors)]},
                })
            except Exception as e:
                logger.warning(f"处理科室 {dept_code} 极坐标数据时出错: {e}")
                continue

        return series_data

    def _prepare_night_ratio_bar_data(
        self,
        night_ratios: Dict[str, float],
        fingerprints: Dict[str, Dict],
    ) -> Dict[str, Any]:
        """准备夜间活动占比柱状图数据

        Args:
            night_ratios: 科室夜间活动占比字典
            fingerprints: 科室指纹数据

        Returns:
            ECharts bar chart 数据
        """
        # 计算所有科室的夜间占比
        dept_night_ratios = {}

        for dept_code, fp in fingerprints.items():
            hourly = np.array(fp.get("hourly_distribution", [0] * 24))
            total = np.sum(hourly)
            if total > 0:
                night_hours = set(range(22, 24)) | set(range(0, 6))
                night_activity = sum(hourly[h] for h in night_hours if h < len(hourly))
                dept_night_ratios[dept_code] = night_activity / total
            else:
                dept_night_ratios[dept_code] = 0.0

        # 如果传入了night_ratios，使用传入的值
        for dept_code, ratio in night_ratios.items():
            dept_night_ratios[dept_code] = ratio

        # 按夜间占比排序
        sorted_depts = sorted(dept_night_ratios.items(), key=lambda x: x[1], reverse=True)

        categories = [d[0] for d in sorted_depts]
        values = [round(d[1] * 100, 2) for d in sorted_depts]  # 转换为百分比

        # 获取科室类型
        dept_types = []
        for dept_code in categories:
            fp = fingerprints.get(dept_code, {})
            dept_types.append(fp.get("dept_type", "未知"))

        return {
            "categories": categories,
            "values": values,
            "dept_types": dept_types,
        }

    def _prepare_monthly_heatmap_data(
        self,
        monthly_changes: List[Dict],
    ) -> Dict[str, Any]:
        """准备月度变化热力图数据

        Args:
            monthly_changes: 月度变化结果列表

        Returns:
            ECharts heatmap 数据
        """
        if not monthly_changes:
            return {"has_data": False}

        # 按科室和月份组织数据
        dept_month_matrix: Dict[str, Dict[str, float]] = {}
        all_months = set()

        for change in monthly_changes:
            dept_code = change.get("dept_code", "未知")
            current_period = change.get("current_period", "")
            change_amount = abs(change.get("change_amount", 0))

            if current_period:
                all_months.add(current_period)
                if dept_code not in dept_month_matrix:
                    dept_month_matrix[dept_code] = {}
                # 相似度相关的变化量需要转换
                if change.get("change_type") == "fingerprint_drift":
                    # 相似度越低分越高
                    dept_month_matrix[dept_code][current_period] = (1 - change_amount) * 100
                else:
                    dept_month_matrix[dept_code][current_period] = min(change_amount, 100)

        if not all_months:
            return {"has_data": False}

        sorted_months = sorted(all_months)
        sorted_depts = sorted(dept_month_matrix.keys())

        # 构建热力图数据
        heatmap_data = []
        for i, dept_code in enumerate(sorted_depts):
            for j, month in enumerate(sorted_months):
                value = dept_month_matrix.get(dept_code, {}).get(month, 0)
                heatmap_data.append([j, i, round(value, 1)])

        return {
            "has_data": True,
            "months": sorted_months,
            "depts": sorted_depts,
            "data": heatmap_data,
            "max": 100,
        }

    def _prepare_alert_list_data(
        self,
        anomalies: List[Dict],
    ) -> Dict[str, Any]:
        """准备异常告警列表数据

        Args:
            anomalies: 异常结果列表

        Returns:
            告警列表数据
        """
        # 按严重程度分组
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

        # 排序并限制显示
        sorted_anomalies = sorted(
            anomalies,
            key=lambda x: severity_order.get(x.get("severity", "low"), 4)
        )

        # 只显示前20个
        display_anomalies = sorted_anomalies[:20]

        # 按严重程度统计
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for a in anomalies:
            sev = a.get("severity", "low")
            if sev in severity_counts:
                severity_counts[sev] += 1

        alerts = []
        for anomaly in display_anomalies:
            anomaly_type = anomaly.get("anomaly_type", "unknown")
            severity = anomaly.get("severity", "low")
            dept_code = anomaly.get("dept_code", "未知")
            dept_type = anomaly.get("dept_type", "未知")
            details = anomaly.get("details", {})
            description = details.get("description", "")

            # 类型中文名
            type_names = {
                "phase_shift": "相位偏移",
                "amplitude_change": "强度变化",
                "night_anomaly": "夜间异常",
                "fingerprint_drift": "指纹漂移",
                "period_expansion": "时段扩展",
            }

            alerts.append({
                "dept_code": dept_code,
                "dept_type": dept_type,
                "type": type_names.get(anomaly_type, anomaly_type),
                "severity": severity,
                "severity_text": {
                    "critical": "严重",
                    "high": "高",
                    "medium": "中",
                    "low": "低",
                }.get(severity, severity),
                "description": description,
                "drift_amount": anomaly.get("drift_amount"),
            })

        return {
            "alerts": alerts,
            "total_count": len(anomalies),
            "severity_counts": severity_counts,
            "has_data": len(alerts) > 0,
        }

    def _prepare_quality_summary_data(
        self,
        quality_report: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """准备数据质量摘要数据

        Args:
            quality_report: 数据质量报告

        Returns:
            数据质量摘要数据
        """
        if not quality_report:
            return {"has_data": False}

        dept_coverage = quality_report.get("dept_coverage", {})

        if not dept_coverage:
            return {"has_data": False}

        # 按覆盖率排序
        sorted_depts = sorted(
            dept_coverage.items(),
            key=lambda x: x[1].get("coverage_rate", 0)
        )

        # 构建表格数据
        table_rows = []
        low_coverage_count = 0

        for dept_code, info in sorted_depts:
            coverage_rate = info.get("coverage_rate", 0)
            active_days = info.get("active_days", 0)
            total_days = info.get("total_days", 0)
            warning = info.get("warning")

            if warning:
                low_coverage_count += 1

            # 警告级别
            if coverage_rate < 0.5:
                warning_level = "critical"
                warning_text = "严重不足"
            elif coverage_rate < 0.7:
                warning_level = "high"
                warning_text = "不足"
            elif coverage_rate < 0.8:
                warning_level = "medium"
                warning_text = "偏低"
            else:
                warning_level = "low"
                warning_text = "正常"

            table_rows.append({
                "dept_code": dept_code,
                "coverage_rate": coverage_rate,
                "coverage_pct": round(coverage_rate * 100, 1),
                "active_days": active_days,
                "total_days": total_days,
                "warning_level": warning_level,
                "warning_text": warning_text,
                "has_warning": warning is not None,
            })

        return {
            "has_data": True,
            "rows": table_rows,
            "low_coverage_count": low_coverage_count,
            "total_depts": len(table_rows),
            "summary": {
                "total_records": quality_report.get("total_records", 0),
                "dept_count": quality_report.get("dept_count", 0),
                "date_range": quality_report.get("date_range", {}),
            }
        }

    def _build_html(
        self,
        polar_data: List[Dict],
        bar_data: Dict[str, Any],
        heatmap_data: Dict[str, Any],
        alert_data: Dict[str, Any],
        type_stats: Dict[str, Dict],
        data_range: Optional[str],
        quality_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """构建完整 HTML 页面

        Args:
            polar_data: Polar chart 数据
            bar_data: Bar chart 数据
            heatmap_data: Heatmap 数据
            alert_data: Alert list 数据
            type_stats: 科室类型统计
            data_range: 数据时间范围
            quality_data: 数据质量摘要数据

        Returns:
            HTML 字符串
        """
        quality_data = quality_data or {"has_data": False}
        # 准备 polar chart 的指标名称
        polar_indicator_names = [f"{h}:00" for h in range(24)]

        # 序列化数据供 JS 使用
        polar_series_json = json.dumps(polar_data, ensure_ascii=False)
        polar_legend_json = json.dumps([s['name'] for s in polar_data], ensure_ascii=False)
        bar_categories_json = json.dumps(bar_data.get('categories', []), ensure_ascii=False)
        bar_values_json = json.dumps(bar_data.get('values', []), ensure_ascii=False)
        bar_types_json = json.dumps(bar_data.get('dept_types', []), ensure_ascii=False)
        bar_max = max(bar_data.get('values', [1])) if bar_data.get('values') else 100

        # 类型卡片 HTML
        type_cards_html = ""
        for dept_type, stats in type_stats.items():
            type_cards_html += '''
            <div class="type-card">
                <div class="type-card-title">''' + f'\U0001F3E5 {dept_type}' + '''</div>
                <div class="type-card-stat">科室数: ''' + str(stats.get('dept_count', 0)) + '''</div>
                <div class="type-card-stat">高峰均值: ''' + f"{stats.get('peak_hour_mean', 0):.1f}" + '''h</div>
                <div class="type-card-stat">强度均值: ''' + f"{stats.get('amplitude_mean', 0):.1f}" + '''</div>
                <div class="type-card-stat">夜间占比: ''' + f"{stats.get('night_ratio_mean', 0):.1%}" + '''</div>
            </div>'''

        # 数据质量摘要表 HTML
        quality_table_html = ""
        if quality_data.get('has_data'):
            quality_summary = quality_data.get('summary', {})
            quality_table_html = '''
            <div class="card full-width">
                <div class="card-title">📋 数据质量摘要</div>
                <div class="quality-summary-bar">
                    <div class="quality-stat">
                        <span class="quality-label">记录总数:</span>
                        <span class="quality-value">''' + str(quality_summary.get('total_records', 0)) + '''</span>
                    </div>
                    <div class="quality-stat">
                        <span class="quality-label">科室数量:</span>
                        <span class="quality-value">''' + str(quality_summary.get('dept_count', 0)) + '''</span>
                    </div>
                    <div class="quality-stat">
                        <span class="quality-label">日期范围:</span>
                        <span class="quality-value">''' + quality_summary.get('date_range', {}).get('start', 'N/A') + ' ~ ' + quality_summary.get('date_range', {}).get('end', 'N/A') + '''</span>
                    </div>
                    '''

            low_count = quality_data.get('low_coverage_count', 0)
            if low_count > 0:
                quality_table_html += '''
                    <div class="quality-stat warning">
                        <span class="quality-label">⚠️ 低覆盖率科室:</span>
                        <span class="quality-value">''' + str(low_count) + ''' 个</span>
                    </div>
                    '''
            quality_table_html += '''
                </div>
                <table class="quality-table">
                    <thead>
                        <tr>
                            <th>科室代码</th>
                            <th>覆盖率</th>
                            <th>活跃天数</th>
                            <th>总天数</th>
                            <th>状态</th>
                        </tr>
                    </thead>
                    <tbody>
                    '''
            for row in quality_data.get('rows', []):
                warning_class = 'warning' if row['has_warning'] else 'normal'
                warning_icon = '⚠️' if row['has_warning'] else '✅'
                quality_table_html += '''
                        <tr class="''' + warning_class + '''">
                            <td>''' + row['dept_code'] + '''</td>
                            <td>''' + str(row['coverage_pct']) + '%' + '''</td>
                            <td>''' + str(row['active_days']) + '''</td>
                            <td>''' + str(row['total_days']) + '''</td>
                            <td class="status-cell">''' + warning_icon + ' ' + row['warning_text'] + '''</td>
                        </tr>
                    '''
            quality_table_html += '''
                    </tbody>
                </table>
            </div>'''

        # 严重程度徽章 HTML
        severity_badges_html = ""
        for sev, count in alert_data.get('severity_counts', {}).items():
            if count > 0:
                sev_text = '严重' if sev == 'critical' else '高' if sev == 'high' else '中' if sev == 'medium' else '低'
                severity_badges_html += '<div class="severity-badge ' + sev + '">' + sev_text + ': ' + str(count) + '</div>'

        # 告警项 HTML
        alerts_html = ""
        if alert_data.get('has_data'):
            for alert in alert_data.get('alerts', []):
                alerts_html += '''
                <div class="alert-item ''' + alert['severity'] + '''">
                    <div class="alert-header">
                        <span class="alert-dept">''' + alert['dept_code'] + '（' + alert['dept_type'] + '''）</span>
                        <span class="alert-type">''' + alert['type'] + '''</span>
                        <span class="alert-severity ''' + alert['severity'] + '''">''' + alert['severity_text'] + '''</span>
                    </div>
                    <div class="alert-desc">''' + alert['description'] + '''</div>
                </div>'''
        else:
            alerts_html = '<div class="no-data">未检测到异常</div>'

        # 热力图部分
        heatmap_html = ""
        heatmap_init_js = ""
        heatmap_resize_js = ""
        if heatmap_data.get('has_data'):
            heatmap_html = '''
            <div class="card full-width">
                <div class="card-title">📅 月度节律变化热力图</div>
                <div id="heatmapChart" class="chart-container"></div>
            </div>'''
            heatmap_init_js = '''
        var heatmapChart = echarts.init(document.getElementById("heatmapChart"));
        var heatmapOption = {
            backgroundColor: "transparent",
            tooltip: {
                formatter: function(params) {
                    return heatmapDepts[params.value[1]] + "<br/>" + heatmapMonths[params.value[0]] + ": " + params.value[2].toFixed(1) + "%";
                }
            },
            grid: {
                left: "3%",
                right: "4%",
                bottom: "15%",
                containLabel: true
            },
            xAxis: {
                type: "category",
                data: heatmapMonths,
                axisLabel: { rotate: 45 },
                splitArea: { show: true }
            },
            yAxis: {
                type: "category",
                data: heatmapDepts,
                splitArea: { show: true }
            },
            visualMap: {
                min: 0,
                max: 100,
                calculable: true,
                orient: "horizontal",
                left: "center",
                bottom: "0%",
                inRange: {
                    color: ["#c6f6d5", "#fefcbf", "#feebc8", "#fed7d7"]
                }
            },
            series: [{
                name: "变化程度",
                type: "heatmap",
                data: heatmapData,
                label: { show: false },
                emphasis: {
                    itemStyle: {
                        shadowBlur: 10,
                        shadowColor: "rgba(0, 0, 0, 0.3)"
                    }
                }
            }]
        };
        heatmapChart.setOption(heatmapOption);'''
            heatmap_resize_js = "heatmapChart.resize();"

        # 数据范围
        data_range_text = ""
        if data_range:
            data_range_text = " | 数据范围: " + data_range

        # 组装完整 HTML - 使用普通字符串拼接避免 f-string 转义问题
        html_parts = []

        # CSS 部分
        css = '''<style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; background: #f5f7fa; color: #333; line-height: 1.6; }
        .container { max-width: 1400px; margin: 0 auto; padding: 20px; }
        .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 12px; margin-bottom: 24px; box-shadow: 0 4px 20px rgba(102, 126, 234, 0.3); }
        .header h1 { font-size: 28px; font-weight: 600; margin-bottom: 8px; }
        .header .meta { font-size: 14px; opacity: 0.9; }
        .stats-bar { display: flex; gap: 20px; margin-top: 16px; flex-wrap: wrap; }
        .stat-item { background: rgba(255,255,255,0.2); padding: 8px 16px; border-radius: 20px; font-size: 13px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(500px, 1fr)); gap: 20px; margin-bottom: 20px; }
        .card { background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
        .card.full-width { grid-column: 1 / -1; }
        .card-title { font-size: 16px; font-weight: 600; color: #333; margin-bottom: 16px; padding-bottom: 12px; border-bottom: 2px solid #f0f0f0; }
        .chart-container { height: 350px; width: 100%; }
        .chart-container-polar { height: 400px; width: 100%; }
        .alert-list { max-height: 400px; overflow-y: auto; }
        .alert-item { padding: 12px; border-radius: 8px; margin-bottom: 8px; background: #f8f9fa; border-left: 4px solid #ddd; }
        .alert-item.critical { background: #fff5f5; border-left-color: #e53e3e; }
        .alert-item.high { background: #fffaf0; border-left-color: #dd6b20; }
        .alert-item.medium { background: #fffff0; border-left-color: #d69e2e; }
        .alert-item.low { background: #f0fff4; border-left-color: #38a169; }
        .alert-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
        .alert-dept { font-weight: 600; color: #333; }
        .alert-type { font-size: 12px; color: #666; background: #eee; padding: 2px 8px; border-radius: 10px; }
        .alert-severity { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 10px; }
        .alert-severity.critical { background: #fed7d7; color: #c53030; }
        .alert-severity.high { background: #feebc8; color: #c05621; }
        .alert-severity.medium { background: #fefcbf; color: #975a16; }
        .alert-severity.low { background: #c6f6d5; color: #276749; }
        .alert-desc { font-size: 13px; color: #666; margin-top: 4px; }
        .severity-summary { display: flex; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }
        .severity-badge { display: flex; align-items: center; gap: 6px; padding: 6px 12px; border-radius: 20px; font-size: 13px; font-weight: 500; }
        .severity-badge.critical { background: #fed7d7; color: #c53030; }
        .severity-badge.high { background: #feebc8; color: #c05621; }
        .severity-badge.medium { background: #fefcbf; color: #975a16; }
        .severity-badge.low { background: #c6f6d5; color: #276749; }
        .no-data { text-align: center; color: #999; padding: 40px; font-size: 14px; }
        .type-summary { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 20px; }
        .type-card { background: white; border-radius: 12px; padding: 16px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
        .type-card-title { font-size: 14px; font-weight: 600; color: #667eea; margin-bottom: 8px; }
        .type-card-stat { font-size: 12px; color: #666; margin-bottom: 4px; }
        .quality-summary-bar { display: flex; gap: 20px; margin-bottom: 16px; flex-wrap: wrap; padding: 12px; background: #f8f9fa; border-radius: 8px; }
        .quality-stat { display: flex; gap: 6px; align-items: center; }
        .quality-stat.warning { color: #c53030; }
        .quality-label { font-size: 13px; color: #666; }
        .quality-value { font-size: 13px; font-weight: 600; color: #333; }
        .quality-stat.warning .quality-value { color: #c53030; }
        .quality-table { width: 100%; border-collapse: collapse; font-size: 13px; }
        .quality-table th { background: #f0f0f0; padding: 10px 12px; text-align: left; font-weight: 600; color: #333; border-bottom: 2px solid #ddd; }
        .quality-table td { padding: 8px 12px; border-bottom: 1px solid #eee; }
        .quality-table tr.warning { background: #fffaf0; }
        .quality-table tr.normal { background: white; }
        .quality-table .status-cell { font-weight: 500; }
        .footer { text-align: center; padding: 20px; color: #999; font-size: 12px; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } .header h1 { font-size: 22px; } }
    </style>'''

        # HTML body 开始
        body_start = '''<div class="container">
        <div class="header">
            <h1>''' + self.title + '''</h1>
            <div class="meta">
                生成时间: ''' + self.report_time + data_range_text + '''
            </div>
            <div class="stats-bar">
                <div class="stat-item">📊 科室数量: ''' + str(len(polar_data)) + '''</div>
                <div class="stat-item">🚨 异常告警: ''' + str(alert_data.get('total_count', 0)) + '''</div>
                <div class="stat-item">🏥 类型数量: ''' + str(len(type_stats)) + '''</div>
            </div>
        </div>

        ''' + type_cards_html + '''

        ''' + quality_table_html + '''

        <div class="grid">
            <div class="card">
                <div class="card-title">📈 科室 24 小时活动指纹（极坐标图）</div>
                <div id="polarChart" class="chart-container-polar"></div>
            </div>

            <div class="card">
                <div class="card-title">🌙 科室夜间活动占比（22:00-06:00）</div>
                <div id="barChart" class="chart-container"></div>
            </div>

            ''' + heatmap_html + '''

            <div class="card full-width">
                <div class="card-title">🚨 异常科室告警列表</div>
                <div class="severity-summary">
                    ''' + severity_badges_html + '''
                </div>
                <div class="alert-list" style="margin-top: 16px;">
                    ''' + alerts_html + '''
                </div>
            </div>
        </div>

        <div class="footer">
            由科室睡眠苏醒节律异常检测系统自动生成
        </div>
    </div>'''

        # JS 数据部分
        js_data = '''    <script type="text/javascript">
        // 科室类型数据（用于热力图）
        var heatmapDepts = ''' + json.dumps(heatmap_data.get('depts', []), ensure_ascii=False) + ''';
        var heatmapMonths = ''' + json.dumps(heatmap_data.get('months', []), ensure_ascii=False) + ''';
        var heatmapData = ''' + json.dumps(heatmap_data.get('data', []), ensure_ascii=False) + ''';

        // 初始化 ECharts
        var polarChart = echarts.init(document.getElementById("polarChart"));
        var barChart = echarts.init(document.getElementById("barChart"));
        ''' + ('''var heatmapChart = echarts.init(document.getElementById("heatmapChart"));''' if heatmap_data.get('has_data') else '') + '''

        // Polar Chart 配置
        var polarOption = {
            backgroundColor: "transparent",
            legend: {
                data: ''' + polar_legend_json + ''',
                bottom: 10,
                type: "scroll",
                textStyle: { fontSize: 11 }
            },
            tooltip: {
                trigger: "item",
                formatter: function(params) {
                    return params.name + ": " + params.value[params.seriesIndex] + "%";
                }
            },
            polar: {
                radius: "65%"
            },
            angleAxis: {
                type: "category",
                data: ''' + json.dumps(polar_indicator_names, ensure_ascii=False) + ''',
                boundaryGap: false,
                splitLine: { show: true, lineStyle: { color: "#eee" } },
                axisLine: { show: true, lineStyle: { color: "#ddd" } },
                axisLabel: { fontSize: 10 }
            },
            radiusAxis: {
                min: 0,
                max: 100,
                splitNumber: 5,
                axisLabel: { formatter: "{value}%", fontSize: 10 },
                splitLine: { lineStyle: { color: "#f0f0f0" } }
            },
            series: ''' + polar_series_json + '''
        };
        polarChart.setOption(polarOption);

        // Bar Chart 配置
        var barOption = {
            backgroundColor: "transparent",
            tooltip: {
                trigger: "axis",
                axisPointer: { type: "shadow" },
                formatter: function(params) {
                    var idx = params[0].dataIndex;
                    var deptType = ''' + bar_types_json + '''[idx];
                    return params[0].name + "<br/>" +
                           "夜间占比: " + params[0].value + "%<br/>" +
                           "科室类型: " + deptType;
                }
            },
            grid: {
                left: "3%",
                right: "4%",
                bottom: "3%",
                containLabel: true
            },
            xAxis: {
                type: "category",
                data: ''' + bar_categories_json + ''',
                axisLabel: { rotate: 45, fontSize: 11 },
                axisLine: { lineStyle: { color: "#ddd" } }
            },
            yAxis: {
                type: "value",
                name: "夜间活动占比(%)",
                nameTextStyle: { fontSize: 11 },
                max: ''' + str(bar_max) + ''',
                axisLabel: { formatter: "{value}%" },
                splitLine: { lineStyle: { color: "#f0f0f0" } }
            },
            series: [{
                name: "夜间占比",
                type: "bar",
                data: ''' + bar_values_json + ''',
                itemStyle: {
                    color: function(params) {
                        var value = params.value;
                        if (value > 30) return "#e53e3e";
                        if (value > 20) return "#dd6b20";
                        if (value > 10) return "#d69e2e";
                        return "#38a169";
                    },
                    borderRadius: [4, 4, 0, 0]
                },
                barWidth: "60%"
            }]
        };
        barChart.setOption(barOption);
        ''' + heatmap_init_js + '''

        // 响应式调整
        window.addEventListener("resize", function() {
            polarChart.resize();
            barChart.resize();
            ''' + heatmap_resize_js + '''
        });
    </script>'''

        # 组装完整 HTML
        html = "<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n    <meta charset=\"UTF-8\">\n    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n    <title>" + self.title + "</title>\n    <script src=\"" + ECHARTS_CDN + "\"></script>\n" + css + "\n</head>\n<body>\n" + body_start + "\n" + js_data + "\n</body>\n</html>"

        return html

    def save_html_report(
        self,
        html_content: str,
        output_file: Union[str, Path],
    ) -> None:
        """保存 HTML 报告到文件

        Args:
            html_content: HTML 内容
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"HTML 报告已保存到: {output_path}")


def generate_html_report(
    fingerprints: Dict[str, Dict],
    anomalies: List[Dict],
    output_file: str,
    monthly_changes: Optional[List[Dict]] = None,
    night_ratios: Optional[Dict[str, float]] = None,
    type_stats: Optional[Dict[str, Dict]] = None,
    data_range: Optional[str] = None,
    title: str = "科室睡眠苏醒节律异常检测报告",
    quality_report: Optional[Dict[str, Any]] = None,
) -> str:
    """便捷函数：生成 HTML 报告

    Args:
        fingerprints: 科室指纹数据
        anomalies: 异常结果列表
        output_file: 输出文件路径
        monthly_changes: 月度变化结果列表
        night_ratios: 科室夜间活动占比字典
        type_stats: 科室类型统计信息
        data_range: 数据时间范围
        title: 报告标题
        quality_report: 数据质量报告

    Returns:
        HTML 报告内容
    """
    visualizer = HTMLVisualizer(title=title)
    return visualizer.generate_html_report(
        fingerprints=fingerprints,
        anomalies=anomalies,
        monthly_changes=monthly_changes,
        night_ratios=night_ratios,
        type_stats=type_stats,
        data_range=data_range,
        output_file=output_file,
        quality_report=quality_report,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO)

    # 测试代码
    sample_file = Path(__file__).parent.parent / "data" / "sample_his_log.csv"

    if sample_file.exists():
        print(f"使用示例数据测试: {sample_file}")

        # 导入相关模块
        from src.data_loader import DataLoader
        from src.rhythm_analyzer import RhythmAnalyzer
        from src.anomaly_detector import AnomalyDetector

        # 加载数据
        loader = DataLoader()
        df = loader.load(str(sample_file))

        # 聚合
        analyzer = RhythmAnalyzer()
        aggregated = analyzer.aggregate_by_dept_hour(df)

        # 计算指纹
        fingerprints = analyzer.compute_all_depts_fingerprint(aggregated)

        # 建立基线并检测异常
        detector = AnomalyDetector()
        detector.build_all_baselines(aggregated)
        anomalies_raw = detector.detect_anomalies(aggregated, fingerprints)
        anomalies = [a.to_dict() for a in anomalies_raw]

        # 计算类型统计
        type_stats = analyzer.compute_type_statistics(fingerprints)

        # 生成报告
        output_file = Path(__file__).parent.parent / "output_test.html"
        html = generate_html_report(
            fingerprints=fingerprints,
            anomalies=anomalies,
            monthly_changes=[],
            type_stats=type_stats,
            output_file=str(output_file),
            title="测试报告 - 科室睡眠苏醒节律异常检测",
        )

        print(f"HTML 报告已生成: {output_file}")
        print(f"HTML size: {len(html)} bytes")
    else:
        print(f"示例数据不存在: {sample_file}")
        sys.exit(1)