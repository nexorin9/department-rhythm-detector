"""科室节律异常 LLM 叙述性报告生成模块

使用 LLM（OpenAI-compatible API）生成科室节律异常叙述性分析报告，
输入异常科室列表 + 偏移量 + 夜间活动比例 + 月度变化摘要，
输出 Markdown 格式的叙述性报告。
支持流式输出（Streaming）。无 API key 时自动降级为结构化文本报告。
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Iterator, Callable

from config import (
    LLM_API_KEY_ENV,
    LLM_BASE_URL_ENV,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

logger = logging.getLogger(__name__)


class ReportGeneratorError(Exception):
    """报告生成异常"""
    pass


# =============================================================================
# Prompt 模板
# =============================================================================

REPORT_SYSTEM_PROMPT = """你是一位医院信息科数据分析专家，专门分析HIS操作日志中的科室活动节律异常。
你的职责是协助医务科、质控科和信息科发现管理问题和数据异常迹象。

分析报告需要：
1. 简洁专业，符合医院内部报告习惯
2. 突出重点异常，避免信息过载
3. 用中性、客观的语言描述问题，不做有罪推定
4. 提供可操作的建议（供人工复核参考）

回复格式为 Markdown。
"""

REPORT_USER_PROMPT_TEMPLATE = """## 科室睡眠苏醒节律异常检测报告

### 一、概述

本次分析基于HIS操作日志，检测全院科室的24小时活动节律异常情况。

**数据范围**：{data_range}
**分析科室数**：{dept_count}
**检测到异常**：{anomaly_count} 项

### 二、异常汇总

{anomaly_summary}

### 三、重点异常详情

{anomaly_details}

### 四、科室类型分层分析

{type_analysis}

### 五、月度变化趋势

{monthly_changes}

### 六、建议行动

{recommendations}

---

*本报告由科室睡眠苏醒节律异常检测系统自动生成，仅供辅助参考，最终结论需人工核实。*
"""


# =============================================================================
# LLM 客户端封装
# =============================================================================

class LLMClient:
    """OpenAI-compatible LLM 客户端封装"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = LLM_MODEL,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
    ):
        """初始化 LLM 客户端

        Args:
            api_key: API key，优先从环境变量读取
            base_url: API base URL，优先从环境变量读取
            model: 模型名称
            temperature: 生成温度
            max_tokens: 最大 token 数
        """
        self.api_key = api_key or os.environ.get(LLM_API_KEY_ENV)
        self.base_url = base_url or os.environ.get(
            LLM_BASE_URL_ENV,
            "https://api.openai.com/v1"
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        self._client = None
        self._available = bool(self.api_key)

    @property
    def is_available(self) -> bool:
        """检查 LLM 是否可用"""
        return self._available

    def _get_client(self):
        """获取或初始化客户端"""
        if not self._available:
            return None

        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                )
            except ImportError:
                logger.warning("openai 库未安装，LLM 报告功能不可用")
                self._available = False
                return None

        return self._client

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        stream_handler: Optional[Callable[[str], None]] = None,
    ) -> str:
        """生成文本

        Args:
            prompt: 用户 prompt
            system_prompt: 系统 prompt
            stream_handler: 流式输出回调函数

        Returns:
            生成的完整文本
        """
        client = self._get_client()
        if client is None:
            raise ReportGeneratorError("LLM 客户端不可用")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            if stream_handler:
                # 流式输出
                full_response = []
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stream=True,
                )
                for chunk in response:
                    if chunk.choices and chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        full_response.append(content)
                        stream_handler(content)
                return "".join(full_response)
            else:
                # 非流式输出
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content

        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            raise ReportGeneratorError(f"LLM 调用失败: {e}")


# =============================================================================
# 报告生成器
# =============================================================================

class ReportGenerator:
    """科室节律异常叙述性报告生成器"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        use_llm: bool = True,
    ):
        """初始化报告生成器

        Args:
            llm_client: LLM 客户端实例
            use_llm: 是否使用 LLM 生成报告，False 则使用结构化文本
        """
        self.llm_client = llm_client or LLMClient()
        self.use_llm = use_llm and self.llm_client.is_available

        if use_llm and not self.llm_client.is_available:
            logger.warning("LLM 不可用，将使用结构化文本报告")

    def _build_anomaly_summary(self, anomalies: List[Dict]) -> str:
        """构建异常汇总

        Args:
            anomalies: 异常列表

        Returns:
            异常汇总文本
        """
        if not anomalies:
            return "未检测到节律异常"

        # 按严重程度统计
        severity_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        type_counts = {}

        for a in anomalies:
            sev = a.get("severity", "low")
            if sev in severity_counts:
                severity_counts[sev] += 1

            anomaly_type = a.get("anomaly_type", "unknown")
            if anomaly_type not in type_counts:
                type_counts[anomaly_type] = 0
            type_counts[anomaly_type] += 1

        lines = [
            f"共检测到 **{len(anomalies)}** 项异常："
        ]

        # 严重程度
        sev_names = {"critical": "严重", "high": "高", "medium": "中", "low": "低"}
        sev_parts = [f"{sev_names.get(k, k)}级 {v} 项" for k, v in severity_counts.items() if v > 0]
        if sev_parts:
            lines.append(f"- 按严重程度：{', '.join(sev_parts)}")

        # 类型
        type_names = {
            "phase_shift": "相位偏移",
            "amplitude_change": "活动强度变化",
            "night_anomaly": "夜间异常活跃",
            "fingerprint_drift": "指纹漂移",
            "period_expansion": "时段异常扩展",
        }
        type_parts = [f"{type_names.get(k, k)} {v} 项" for k, v in type_counts.items() if v > 0]
        if type_parts:
            lines.append(f"- 按类型：{', '.join(type_parts)}")

        return "\n".join(lines)

    def _build_anomaly_details(self, anomalies: List[Dict]) -> str:
        """构建重点异常详情

        Args:
            anomalies: 异常列表

        Returns:
            异常详情文本
        """
        if not anomalies:
            return "无"

        # 按严重程度排序，取前10项
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sorted_anomalies = sorted(
            anomalies,
            key=lambda x: severity_order.get(x.get("severity", "low"), 4)
        )[:10]

        lines = []
        for a in sorted_anomalies:
            dept_code = a.get("dept_code", "未知")
            dept_type = a.get("dept_type", "未知")
            anomaly_type = a.get("anomaly_type", "unknown")
            severity = a.get("severity", "low")
            details = a.get("details", {})
            description = details.get("description", "无描述")

            sev_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(severity, "⚪")
            type_name = {
                "phase_shift": "相位偏移",
                "amplitude_change": "强度变化",
                "night_anomaly": "夜间异常",
                "fingerprint_drift": "指纹漂移",
                "period_expansion": "时段扩展",
            }.get(anomaly_type, anomaly_type)

            drift = a.get("drift_amount")
            drift_str = f"（偏移 {drift:.1f}h）" if drift is not None else ""

            lines.append(
                f"- **{dept_code}**（{dept_type}）{sev_emoji} {type_name}{drift_str}\n"
                f"  {description}"
            )

        if len(sorted_anomalies) < len(anomalies):
            lines.append(f"\n*...还有 {len(anomalies) - len(sorted_anomalies)} 项异常，详见 HTML 报告*")

        return "\n".join(lines)

    def _build_type_analysis(self, type_stats: Dict[str, Dict]) -> str:
        """构建科室类型分层分析

        Args:
            type_stats: 科室类型统计

        Returns:
            类型分析文本
        """
        if not type_stats:
            return "无科室类型统计数据"

        lines = []
        for dept_type, stats in type_stats.items():
            dept_count = stats.get("dept_count", 0)
            peak_hour = stats.get("peak_hour_mean", 0)
            amplitude = stats.get("amplitude_mean", 0)
            night_ratio = stats.get("night_ratio_mean", 0)

            lines.append(
                f"- **{dept_type}**（{dept_count} 个科室）：\n"
                f"  高峰时刻均值 {peak_hour:.1f}h，强度均值 {amplitude:.1f}，"
                f"夜间活动占比 {night_ratio:.1%}"
            )

        return "\n".join(lines) if lines else "无"

    def _build_monthly_changes(self, monthly_changes: List[Dict]) -> str:
        """构建月度变化趋势

        Args:
            monthly_changes: 月度变化列表

        Returns:
            月度变化文本
        """
        if not monthly_changes:
            return "无月度变化数据（需要至少两个月数据才能分析）"

        # 按科室分组
        dept_changes: Dict[str, List[Dict]] = {}
        for change in monthly_changes:
            dept_code = change.get("dept_code", "未知")
            if dept_code not in dept_changes:
                dept_changes[dept_code] = []
            dept_changes[dept_code].append(change)

        lines = [f"共检测到 {len(monthly_changes)} 项月度变化，涉及 {len(dept_changes)} 个科室："]

        # 取前5个变化最大的科室
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sorted_depts = sorted(
            dept_changes.items(),
            key=lambda x: min(
                severity_order.get(c.get("severity", "low"), 4)
                for c in x[1]
            )
        )[:5]

        for dept_code, changes in sorted_depts:
            change = changes[0]  # 取最严重的
            change_type = change.get("change_type", "unknown")
            severity = change.get("severity", "low")
            current_period = change.get("current_period", "")
            previous_period = change.get("previous_period", "")

            sev_emoji = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(severity, "⚪")
            type_name = {
                "fingerprint_drift": "指纹漂移",
                "amplitude_sudden_change": "强度突变",
                "period_expansion": "时段扩展",
            }.get(change_type, change_type)

            lines.append(
                f"- **{dept_code}** {sev_emoji} {type_name} "
                f"（{previous_period} → {current_period}）"
            )

        if len(dept_changes) > 5:
            lines.append(f"\n*...还有 {len(dept_changes) - 5} 个科室存在变化*")

        return "\n".join(lines)

    def _build_recommendations(self, anomalies: List[Dict], type_stats: Dict[str, Dict]) -> str:
        """构建建议行动

        Args:
            anomalies: 异常列表
            type_stats: 科室类型统计

        Returns:
            建议行动文本
        """
        if not anomalies:
            return "继续保持当前工作节奏，定期监测节律变化。"

        # 按严重程度分组
        critical = [a for a in anomalies if a.get("severity") == "critical"]
        high = [a for a in anomalies if a.get("severity") == "high"]

        lines = []

        if critical:
            lines.append("### 紧急关注")
            lines.append("以下科室存在严重异常，建议立即人工核查：")
            for a in critical[:3]:
                lines.append(f"- {a.get('dept_code', '未知')}（{a.get('dept_type', '未知')}）：{a.get('details', {}).get('description', '')}")

        if high:
            lines.append("\n### 次高优先级")
            lines.append("以下科室存在高度异常，建议尽快安排核查：")
            for a in high[:5]:
                lines.append(f"- {a.get('dept_code', '未知')}（{a.get('dept_type', '未知')}）：{a.get('details', {}).get('description', '')}")

        lines.append("\n### 一般建议")
        lines.append("1. 对异常科室的历史操作日志进行人工复核")
        lines.append("2. 核实是否存在系统接口故障或数据上报延迟")
        lines.append("3. 如确认节律异常与业务变更相关，请更新系统基线")
        lines.append("4. 建议每月定期运行本检测，监测节律变化趋势")

        return "\n".join(lines)

    def _build_fallback_report(
        self,
        anomalies: List[Dict],
        fingerprints: Dict[str, Dict],
        type_stats: Dict[str, Dict],
        monthly_changes: List[Dict],
        data_range: Optional[str] = None,
    ) -> str:
        """构建结构化文本报告（无 LLM 时使用）

        Args:
            anomalies: 异常列表
            fingerprints: 科室指纹
            type_stats: 科室类型统计
            monthly_changes: 月度变化
            data_range: 数据范围

        Returns:
            Markdown 格式报告
        """
        dept_count = len(fingerprints)
        anomaly_count = len(anomalies)

        report = f"""# 科室睡眠苏醒节律异常检测报告

## 一、概述

- **数据范围**：{data_range or "未知"}
- **分析科室数**：{dept_count}
- **检测到异常**：{anomaly_count} 项

## 二、异常汇总

{self._build_anomaly_summary(anomalies)}

## 三、重点异常详情

{self._build_anomaly_details(anomalies)}

## 四、科室类型分层分析

{self._build_type_analysis(type_stats)}

## 五、月度变化趋势

{self._build_monthly_changes(monthly_changes)}

## 六、建议行动

{self._build_recommendations(anomalies, type_stats)}

---
*本报告由科室睡眠苏醒节律异常检测系统自动生成*
*LLM 报告功能未启用（请配置 API key），此为结构化文本版本*
"""

        return report

    def generate_report(
        self,
        anomalies: List[Dict],
        fingerprints: Dict[str, Dict],
        type_stats: Optional[Dict[str, Dict]] = None,
        monthly_changes: Optional[List[Dict]] = None,
        data_range: Optional[str] = None,
        output_file: Optional[Union[str, Path]] = None,
        stream_handler: Optional[Callable[[str], None]] = None,
    ) -> str:
        """生成叙述性报告

        Args:
            anomalies: 异常结果列表
            fingerprints: 科室指纹数据
            type_stats: 科室类型统计信息
            monthly_changes: 月度变化结果列表
            data_range: 数据时间范围
            output_file: 可选，输出文件路径
            stream_handler: 流式输出回调函数

        Returns:
            生成的报告内容（Markdown 格式）
        """
        type_stats = type_stats or {}
        monthly_changes = monthly_changes or []
        dept_count = len(fingerprints)
        anomaly_count = len(anomalies)

        # 如果 LLM 不可用或被禁用，使用结构化文本报告
        if not self.use_llm:
            report = self._build_fallback_report(
                anomalies, fingerprints, type_stats, monthly_changes, data_range
            )
            if output_file:
                self._save_report(report, output_file)
            return report

        # 构建 prompt
        prompt = REPORT_USER_PROMPT_TEMPLATE.format(
            data_range=data_range or "未知",
            dept_count=dept_count,
            anomaly_count=anomaly_count,
            anomaly_summary=self._build_anomaly_summary(anomalies),
            anomaly_details=self._build_anomaly_details(anomalies),
            type_analysis=self._build_type_analysis(type_stats),
            monthly_changes=self._build_monthly_changes(monthly_changes),
            recommendations=self._build_recommendations(anomalies, type_stats),
        )

        try:
            # 调用 LLM 生成报告
            report = self.llm_client.generate(
                prompt=prompt,
                system_prompt=REPORT_SYSTEM_PROMPT,
                stream_handler=stream_handler,
            )

            if output_file:
                self._save_report(report, output_file)

            return report

        except ReportGeneratorError as e:
            logger.warning(f"LLM 报告生成失败: {e}，降级为结构化文本报告")
            # LLM 调用失败，降级为结构化文本
            report = self._build_fallback_report(
                anomalies, fingerprints, type_stats, monthly_changes, data_range
            )
            if output_file:
                self._save_report(report, output_file)
            return report

    def _save_report(self, content: str, output_file: Union[str, Path]) -> None:
        """保存报告到文件

        Args:
            content: 报告内容
            output_file: 输出文件路径
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 根据扩展名确定格式
        suffix = output_path.suffix.lower()
        if suffix == ".json":
            import json
            # 保存为 JSON 格式
            report_data = {"report": content, "format": "markdown"}
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(report_data, f, ensure_ascii=False, indent=2)
        else:
            # 保存为 Markdown 格式
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(content)

        logger.info(f"报告已保存到: {output_path}")

    def generate_streaming_report(
        self,
        anomalies: List[Dict],
        fingerprints: Dict[str, Dict],
        type_stats: Optional[Dict[str, Dict]] = None,
        monthly_changes: Optional[List[Dict]] = None,
        data_range: Optional[str] = None,
    ) -> Iterator[str]:
        """流式生成报告（生成器）

        Args:
            anomalies: 异常结果列表
            fingerprints: 科室指纹数据
            type_stats: 科室类型统计信息
            monthly_changes: 月度变化结果列表
            data_range: 数据时间范围

        Yields:
            报告内容片段
        """
        type_stats = type_stats or {}
        monthly_changes = monthly_changes or []

        if not self.use_llm:
            # 非流式模式，直接返回完整报告
            report = self._build_fallback_report(
                anomalies, fingerprints, type_stats, monthly_changes, data_range
            )
            yield report
            return

        prompt = REPORT_USER_PROMPT_TEMPLATE.format(
            data_range=data_range or "未知",
            dept_count=len(fingerprints),
            anomaly_count=len(anomalies),
            anomaly_summary=self._build_anomaly_summary(anomalies),
            anomaly_details=self._build_anomaly_details(anomalies),
            type_analysis=self._build_type_analysis(type_stats),
            monthly_changes=self._build_monthly_changes(monthly_changes),
            recommendations=self._build_recommendations(anomalies, type_stats),
        )

        try:
            for chunk in self.llm_client.generate(
                prompt=prompt,
                system_prompt=REPORT_SYSTEM_PROMPT,
            ):
                yield chunk
        except ReportGeneratorError:
            # 降级为结构化文本
            report = self._build_fallback_report(
                anomalies, fingerprints, type_stats, monthly_changes, data_range
            )
            yield report


# =============================================================================
# 便捷函数
# =============================================================================

def generate_narrative_report(
    anomalies: List[Dict],
    fingerprints: Dict[str, Dict],
    type_stats: Optional[Dict[str, Dict]] = None,
    monthly_changes: Optional[List[Dict]] = None,
    data_range: Optional[str] = None,
    output_file: Optional[str] = None,
    use_llm: bool = True,
) -> str:
    """便捷函数：生成叙述性报告

    Args:
        anomalies: 异常结果列表
        fingerprints: 科室指纹数据
        type_stats: 科室类型统计信息
        monthly_changes: 月度变化结果列表
        data_range: 数据时间范围
        output_file: 可选，输出文件路径
        use_llm: 是否使用 LLM

    Returns:
        生成的报告内容
    """
    generator = ReportGenerator(use_llm=use_llm)
    return generator.generate_report(
        anomalies=anomalies,
        fingerprints=fingerprints,
        type_stats=type_stats,
        monthly_changes=monthly_changes,
        data_range=data_range,
        output_file=output_file,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO)

    # 测试代码
    sample_file = Path(__file__).parent.parent / "data" / "sample_his_log.csv"

    if sample_file.exists():
        print(f"使用示例数据测试报告生成: {sample_file}")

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

        # 建立基线并检测异常
        detector = AnomalyDetector()
        detector.build_all_baselines(aggregated)
        fingerprints = analyzer.compute_all_depts_fingerprint(aggregated)
        anomalies_raw = detector.detect_anomalies(aggregated, fingerprints)
        anomalies = [a.to_dict() for a in anomalies_raw]

        # 计算类型统计
        type_stats = analyzer.compute_type_statistics(fingerprints)

        # 生成报告（使用结构化文本模式）
        print("\n" + "=" * 60)
        print("生成结构化文本报告（无 LLM）")
        print("=" * 60 + "\n")

        generator = ReportGenerator(use_llm=False)
        report = generator.generate_report(
            anomalies=anomalies,
            fingerprints=fingerprints,
            type_stats=type_stats,
            monthly_changes=[],
            data_range="2024-01",
        )

        print(report)
    else:
        print(f"示例数据不存在: {sample_file}")
        sys.exit(1)