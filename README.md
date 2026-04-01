# 科室睡眠苏醒节律异常检测系统

从 HIS 操作日志提取科室 24 小时活动节律，检测节律偏移和夜间异常活跃，生成可解释的节律异常报告，帮助医务科、质控科和信息科发现管理问题和数据造假迹象。

## 功能特性

- **节律指纹分析**：基于 FFT 提取每个科室的 24 小时活动主周期，生成可视化的节律指纹
- **节律偏移检测**：对比历史基线，检测高峰时刻异常偏移（阈值 2 小时）
- **夜间异常活跃检测**：识别夜间（22:00-06:00）活动占比异常上升的科室
- **月度变化追踪**：对比相邻月份节律变化，发现渐进式异常
- **科室类型分层**：按内科系、外科系、ICU、急诊、门诊分别建立基线
- **数据质量报告**：检测日志覆盖率，识别数据不完整的科室
- **HTML 可视化看板**：生成内联 CSS/JS 的独立 HTML 报告
- **LLM 叙述性报告**：自动生成科室异常分析的自然语言报告（可选）

## 输入数据格式

```csv
科室代码,操作类型,操作时间
DEPT001,登录,2024-01-15 08:23:15
DEPT001,开医嘱,2024-01-15 08:25:32
DEPT002,病历书写,2024-01-15 09:12:00
```

支持的输入格式：CSV、JSON、Excel

## 使用方法

### Python 环境安装

```bash
cd department-rhythm-detector
pip install -r requirements.txt
```

### CLI 使用

```bash
# 完整分析（生成 HTML + LLM 报告）
node cli.js --input data/sample_his_log.csv --output report.html

# 禁用 LLM 报告
node cli.js --input data/sample_his_log.csv --no-llm --output report.html

# 指定基线月数
node cli.js --input data/sample_his_log.csv --baseline 6 --output report.html

# 输出 JSON 格式
node cli.js --input data/sample_his_log.csv --format json --output result.json
```

### Python API 使用

```python
from src.data_loader import DataLoader
from src.rhythm_analyzer import RhythmAnalyzer
from src.anomaly_detector import AnomalyDetector
from src.visualizer import Visualizer

# 加载数据
loader = DataLoader()
df = loader.load("data/sample_his_log.csv")

# 提取节律
analyzer = RhythmAnalyzer()
rhythm_matrix = analyzer.aggregate(df)

# 检测异常
detector = AnomalyDetector()
anomalies = detector.detect(rhythm_matrix)

# 生成报告
viz = Visualizer()
viz.generate_html(anomalies, "report.html")
```

## 技术栈

- **数据分析**：pandas, numpy, scipy, scikit-learn
- **可视化**：matplotlib, seaborn, ECharts
- **CLI**：Node.js, TypeScript, commander, ora, chalk
- **报告生成**：Jinja2, OpenAI API (可选)
- **数据验证**：pydantic

## 项目结构

```
department-rhythm-detector/
├── .gitignore
├── README.md
├── buymeacoffee.png
├── requirements.txt
├── package.json
├── config.py
├── cli.js
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── rhythm_analyzer.py
│   ├── anomaly_detector.py
│   ├── report_generator.py
│   └── visualizer.py
├── data/
│   └── sample_his_log.csv
└── templates/
```

## 配置说明

科室类型映射可在 `config.py` 中配置：

```python
DEPT_TYPES = {
    "内科系": ["DEPT001", "DEPT002"],
    "外科系": ["DEPT003", "DEPT004"],
    "ICU": ["DEPT005"],
    "急诊": ["DEPT006"],
    "门诊": ["DEPT007"]
}
```

## 科室类型说明

| 类型 | 说明 | 正常作息 |
|------|------|----------|
| 内科系 | 普通内科、综合内科 | 白班为主 |
| 外科系 | 外科、手术室 | 手术时段活跃 |
| ICU | 重症监护 | 24小时轮转 |
| 急诊 | 急诊科 | 夜班为主 |
| 门诊 | 门诊科室 | 白天活跃 |

## 异常判定标准

- **节律偏移**：当月高峰时刻 vs 历史基线偏移 > 2 小时
- **夜间异常**：夜间活动占比 > 历史均值 + 2σ
- **强度突变**：当月 vs 上月振幅变化 > 30%

## 输出报告解读指南

### HTML 报告结构

生成的 HTML 报告包含以下模块：

1. **报告头部**
   - 标题、数据时间范围、生成时间
   - 数据质量摘要（科室覆盖率统计）

2. **科室 24 小时指纹图（Polar Chart）**
   - 极坐标图展示科室全天活动分布
   - 外圈越大表示该时段活动越密集
   - 可多科室叠加对比（不同颜色）

3. **夜间活动占比柱状图**
   - 横轴：科室代码
   - 纵轴：夜间（22:00-06:00）活动占比（%）
   - 红色标注超过基线 + 2σ 的异常科室

4. **月度变化热力图**
   - 横向：科室
   - 纵向：月份
   - 颜色深浅：活动强度（越亮=越活跃）
   - 用于观察长期趋势变化

5. **异常告警列表**
   - 按风险等级排序（高/中/低）
   - 每条告警包含：科室、异常类型、具体数值、偏移量

### LLM 叙述性报告解读

LLM 生成的 Markdown 报告包含：

- **异常总结**：本周期发现的所有异常科室列表
- **原因分析**：对每类异常的可能的解释（数据波动、季节性、系统切换等）
- **建议行动**：针对不同异常类型建议的后续处理

### JSON 输出格式

```json
{
  "anomalies": [
    {
      "dept_code": "DEPT001",
      "anomaly_type": "rhythm_shift",
      "severity": "high",
      "details": {
        "baseline_peak_hour": 9,
        "current_peak_hour": 14,
        "shift_hours": 5
      }
    }
  ],
  "data_quality": {
    "DEPT001": { "coverage": 0.95, "warning": null },
    "DEPT002": { "coverage": 0.72, "warning": "coverage_below_80pct" }
  }
}
```

## 科室类型配置说明

### 默认配置

`config.py` 中预设了五种科室类型：

```python
DEPT_TYPES = {
    "内科系": ["DEPT001", "DEPT002", ...],
    "外科系": ["DEPT003", "DEPT004", ...],
    "ICU": ["DEPT005"],
    "急诊": ["DEPT006"],
    "门诊": ["DEPT007"]
}
```

### 自定义配置

支持通过 JSON 文件自定义科室分类：

```json
{
  "内科系": ["NEURO", "CARDIO", "PULMO"],
  "外科系": ["SURG", "ORTHO"],
  "ICU": ["ICU"],
  "急诊": ["ER"],
  "门诊": ["OUTP"]
}
```

使用方式：
```bash
node cli.js --input data/sample_his_log.csv --dept-types custom_types.json
```

### 配置注意事项

- 同一科室只能属于一个类型
- 未配置的科室归入"其他"类
- 建议配置至少 3 个月的历史数据以建立准确基线

## FAQ

### Q: 输入数据需要多长时间的历史记录？

建议**至少 3 个月**，最好 6 个月以上。数据太少会导致基线不准确，异常检测灵敏度下降。

### Q: 支持哪些 HIS 系统导出的日志格式？

支持三种格式：
- **CSV**：科室代码、操作类型、操作时间（必需三列）
- **JSON**：数组格式，每条记录含 `dept_code`、`action`、`timestamp` 字段
- **Excel**：同上三列，支持 `.xlsx` 和 `.xls`

字段映射可通过 `config.py` 自定义。

### Q: LLM 报告需要 API Key 吗？

可选。如需生成自然语言叙述性报告，需要配置 OpenAI API Key 或兼容接口：

```bash
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY=sk-xxx
```

如未配置或使用 `--no-llm`，系统会输出结构化的 JSON/Text 报告。

### Q: 如何处理数据覆盖率低于 80% 的科室？

数据覆盖率 < 80% 的科室会在报告中标注**数据质量警告**，但不会直接排除：
- 低于 80% 的科室仍会分析，但结论可靠性降低
- 建议结合数据质量警告综合判断

### Q: 能否部署为 Web 服务？

当前版本为 CLI 工具，支持 Python API 调用。如需 Web 服务，可通过 FastAPI 封装 CLI 功能，或直接调用 `src/` 下的 Python 模块。

### Q: 异常检测的阈值可以调整吗？

可以。编辑 `config.py` 中的阈值参数：

```python
RHYTHM_SHIFT_THRESHOLD_HOURS = 2  # 节律偏移阈值
NIGHT_ANOMALY_STD = 2             # 夜间异常标准差倍数
AMPLITUDE_CHANGE_THRESHOLD = 0.3   # 强度突变阈值（30%）
COVERAGE_WARNING_THRESHOLD = 0.8    # 数据覆盖率警告阈值
```

### Q: 支持多语言报告吗？

当前支持中文报告（LLM 报告语言取决于 API 配置）。英文版本可通过 `--locale en` 参数（未来版本支持）输出。

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
