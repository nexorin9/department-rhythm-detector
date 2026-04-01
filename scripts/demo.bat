@echo off
REM =============================================================================
REM 科室睡眠苏醒节律异常检测系统 - 演示脚本 (Windows)
REM =============================================================================
REM 用法:
REM   demo.bat [选项]
REM
REM 选项:
REM   --quick      快速演示（7天数据，少量科室）
REM   --full       完整演示（90天数据，6个科室）默认
REM   --no-llm     禁用 LLM 报告生成
REM   --verbose    显示详细输出
REM =============================================================================

setlocal enabledelayedexpansion

set "PROJECT_ROOT=%~dp0.."
cd /d "%PROJECT_ROOT%"

REM 解析参数
set "MODE=full"
set "NO_LLM="
set "VERBOSE="
set "DATA_OUTPUT=data\demo_his_log.csv"

:parse_args
if "%~1"=="" goto done_parsing
if "%~1"=="--quick" set "MODE=quick" & shift & goto parse_args
if "%~1"=="--full" set "MODE=full" & shift & goto parse_args
if "%~1"=="--no-llm" set "NO_LLM=--no-llm" & shift & goto parse_args
if "%~1"=="--verbose" set "VERBOSE=--verbose" & shift & goto parse_args
shift
goto parse_args

:done_parsing

REM 打印横幅
echo.
echo #############################################################################
echo #     科室睡眠苏醒节律异常检测系统 - 演示程序
echo #     Department Activity Rhythm Anomaly Detector
echo #############################################################################
echo.

REM 检查环境
echo [检查环境]

where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    python --version 2>&1 | findstr /V "Python"
    echo   [OK] Python
) else (
    echo   [FAIL] Python: 未找到
    exit /b 1
)

where node >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    node --version 2>&1
    echo   [OK] Node.js
    set "HAS_NODE=1"
) else (
    echo   [WARN] Node.js: 未找到（CLI 将不可用）
    set "HAS_NODE=0"
)

echo.

REM 安装依赖
echo [安装 Python 依赖]
pip install -r requirements.txt -q
if %ERRORLEVEL% EQU 0 (
    echo   [OK] 依赖安装完成
) else (
    echo   [FAIL] 依赖安装失败
    exit /b 1
)
echo.

REM 生成样本数据
echo [生成样本数据]

if "%MODE%"=="quick" (
    set DAYS=7
    set DEPTS=3
    echo   模式: 快速演示
    echo   天数: %DAYS%
    echo   科室: %DEPTS%
) else (
    set DAYS=90
    set DEPTS=6
    echo   模式: 完整演示
    echo   天数: %DAYS%
    echo   科室: %DEPTS%
)

python scripts\generate_sample_data.py --output %DATA_OUTPUT% --days %DAYS% --depts %DEPTS% --seed 42
echo.

REM 运行分析
echo [运行节律分析]

python -c "
import sys
sys.path.insert(0, 'src')
from data_loader import load_his_log
from rhythm_analyzer import RhythmAnalyzer
from anomaly_detector import AnomalyDetector
from visualizer import Visualizer

print('  加载数据...')
df = load_his_log('%DATA_OUTPUT%')
print(f'    记录数: {len(df)}')

print('  提取节律特征...')
analyzer = RhythmAnalyzer()
fingerprints = analyzer.extract_fingerprints(df)
print(f'    科室数: {len(fingerprints)}')

print('  检测异常...')
detector = AnomalyDetector()
anomalies = detector.detect_all(fingerprints)
print(f'    异常数: {len(anomalies)}')

print('  生成 HTML 报告...')
import os
os.makedirs('output', exist_ok=True)
viz = Visualizer()
report_path = 'output/demo_report.html'
viz.generate_html_report(fingerprints, anomalies, report_path)
print(f'    报告: {report_path}')

print('')
print('='*50)
print('分析完成!')
print('='*50)
"

echo.

REM 运行 CLI（如果 Node.js 可用）
if "%HAS_NODE%"=="1" (
    echo [运行 CLI 分析]
    node cli.js --input %DATA_OUTPUT% --output "output\demo_cli_report.html" --baseline 3 %NO_LLM% %VERBOSE%
    echo.
)

:show_results
echo [演示完成]
echo.
echo 生成的报告文件:
echo   * output\demo_report.html        - HTML 可视化报告^(直接生成^)
if "%HAS_NODE%"=="1" (
    echo   * output\demo_cli_report.html   - HTML 报告^ CLI 生成^
)
echo.
echo 样本数据文件:
echo   * %DATA_OUTPUT%
echo.
echo 演示完成!
echo.

endlocal
