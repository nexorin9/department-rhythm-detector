#!/bin/bash
# =============================================================================
# 科室睡眠苏醒节律异常检测系统 - 演示脚本
# =============================================================================
# 用法:
#   ./scripts/demo.sh [选项]
#
# 选项:
#   --quick      快速演示（7天数据，少量科室）
#   --full       完整演示（90天数据，6个科室）默认
#   --no-llm     禁用 LLM 报告生成
#   --verbose    显示详细输出
# =============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# 项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# 默认配置
MODE="full"
NO_LLM=""
VERBOSE=""
DATA_OUTPUT="data/demo_his_log.csv"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            MODE="quick"
            shift
            ;;
        --full)
            MODE="full"
            shift
            ;;
        --no-llm)
            NO_LLM="--no-llm"
            shift
            ;;
        --verbose)
            VERBOSE="--verbose"
            shift
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

# 打印横幅
print_banner() {
    echo -e "${CYAN}"
    echo -e "╔══════════════════════════════════════════════════════════╗"
    echo -e "║     科室睡眠苏醒节律异常检测系统 - 演示程序               ║"
    echo -e "║     Department Activity Rhythm Anomaly Detector          ║"
    echo -e "╚══════════════════════════════════════════════════════════╝"
    echo -e "${NC}"
}

# 检查环境
check_environment() {
    echo -e "${BOLD}[检查环境]${NC}"

    # 检查 Python
    if command -v python &> /dev/null; then
        PYTHON_VERSION=$(python --version 2>&1)
        echo -e "  ${GREEN}✓${NC} Python: $PYTHON_VERSION"
    else
        echo -e "  ${RED}✗${NC} Python: 未找到"
        exit 1
    fi

    # 检查 Node.js (可选)
    if command -v node &> /dev/null; then
        NODE_VERSION=$(node --version 2>&1)
        echo -e "  ${GREEN}✓${NC} Node.js: $NODE_VERSION"
        HAS_NODE=1
    else
        echo -e "  ${YELLOW}⚠${NC} Node.js: 未找到（CLI 将不可用）"
        HAS_NODE=0
    fi

    # 检查依赖
    echo -e "\n${BOLD}[检查依赖]${NC}"
    if [ -f "requirements.txt" ]; then
        echo -e "  ${GREEN}✓${NC} requirements.txt 存在"
    else
        echo -e "  ${RED}✗${NC} requirements.txt 未找到"
        exit 1
    fi

    echo ""
}

# 安装依赖
install_deps() {
    echo -e "${BOLD}[安装 Python 依赖]${NC}"

    # 尝试安装，跳过已安装的包
    if pip install -r requirements.txt --quiet --disable-pip-version-check 2>/dev/null; then
        echo -e "  ${GREEN}✓${NC} 依赖安装完成"
    else
        # 如果失败，尝试逐个安装
        echo -e "  ${YELLOW}⚠${NC} 批量安装失败，尝试逐个检查..."
        while IFS= read -r pkg; do
            # 跳过空行和注释
            [[ -z "$pkg" || "$pkg" =~ ^# ]] && continue
            pip install "$pkg" --quiet --disable-pip-version-check 2>/dev/null || true
        done < requirements.txt
        echo -e "  ${GREEN}✓${NC} 依赖检查完成"
    fi
    echo ""
}

# 生成样本数据
generate_data() {
    echo -e "${BOLD}[生成样本数据]${NC}"

    if [ "$MODE" = "quick" ]; then
        DAYS=7
        DEPTS=3
        echo -e "  模式: 快速演示"
        echo -e "  天数: $DAYS"
        echo -e "  科室: $DEPTS"
    else
        DAYS=90
        DEPTS=6
        echo -e "  模式: 完整演示"
        echo -e "  天数: $DAYS"
        echo -e "  科室: $DEPTS"
    fi

    # 运行数据生成脚本
    python scripts/generate_sample_data.py \
        --output "$DATA_OUTPUT" \
        --days $DAYS \
        --depts $DEPTS \
        --seed 42

    echo ""
}

# 运行分析（Python 直接调用）
run_analysis_python() {
    echo -e "${BOLD}[运行节律分析]${NC}"

    # 使用 cli_wrapper 执行分析
    python src/cli_wrapper.py \
        --input "$DATA_OUTPUT" \
        --output "output/demo_report.html" \
        --no-llm

    echo ""
}

# 运行 CLI（如果 Node.js 可用）
run_analysis_cli() {
    if [ $HAS_NODE -eq 0 ]; then
        echo -e "${YELLOW}⚠ Node.js 不可用，跳过 CLI 演示${NC}"
        return
    fi

    echo -e "${BOLD}[运行 CLI 分析]${NC}"

    # 运行 CLI
    node cli.js \
        --input "$DATA_OUTPUT" \
        --output "output/demo_cli_report.html" \
        --baseline 3 \
        $NO_LLM \
        $VERBOSE

    echo ""
}

# 显示结果
show_results() {
    echo -e "${BOLD}[演示完成]${NC}"
    echo ""
    echo -e "生成的报告文件:"
    echo -e "  ${BLUE}•${NC} output/demo_report.html        - HTML 可视化报告（直接生成）"
    if [ $HAS_NODE -eq 1 ]; then
        echo -e "  ${BLUE}•${NC} output/demo_cli_report.html   - HTML 报告（CLI 生成）"
    fi
    echo ""
    echo -e "样本数据文件:"
    echo -e "  ${BLUE}•${NC} $DATA_OUTPUT"
    echo ""
    echo -e "${GREEN}演示完成！${NC}"
    echo ""
}

# 主流程
main() {
    print_banner
    check_environment
    install_deps
    generate_data
    run_analysis_python
    run_analysis_cli
    show_results
}

main "$@"
