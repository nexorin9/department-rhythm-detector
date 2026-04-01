#!/usr/bin/env node

/**
 * 科室睡眠苏醒节律异常检测系统 CLI
 *
 * 用法:
 *   node cli.js --input <file> [options]
 *
 * 选项:
 *   --input <path>          输入 HIS 操作日志文件 (CSV/JSON/Excel)
 *   --output <path>         输出报告路径 (默认: output/report.html)
 *   --format <type>         输出格式: html, markdown, json (默认: html)
 *   --baseline <months>     基线月数 (默认: 3)
 *   --dept-types <path>     科室类型映射文件 (JSON)
 *   --no-llm                禁用 LLM 报告生成
 *   --verbose               显示详细输出
 *   --help                  显示帮助信息
 */

import { spawn } from 'child_process';
import { existsSync, createReadStream, createWriteStream } from 'fs';
import { dirname, resolve, join } from 'path';
import { fileURLToPath } from 'url';
import { createRequire } from 'module';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// 彩色输出辅助函数
const chalk = {
  green: (text) => `\x1b[32m${text}\x1b[0m`,
  yellow: (text) => `\x1b[33m${text}\x1b[0m`,
  red: (text) => `\x1b[31m${text}\x1b[0m`,
  blue: (text) => `\x1b[34m${text}\x1b[0m`,
  cyan: (text) => `\x1b[36m${text}\x1b[0m`,
  gray: (text) => `\x1b[90m${text}\x1b[0m`,
  bold: (text) => `\x1b[1m${text}\x1b[0m`,
};

// 简单的 ora 实现（避免依赖问题）
class SimpleSpinner {
  constructor(text) {
    this.text = text;
    this.frames = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
    this.frameIndex = 0;
    this.interval = null;
    this.started = false;
  }

  start() {
    if (this.started) return;
    this.started = true;
    process.stdout.write(this._getFrame());
    this.interval = setInterval(() => {
      process.stdout.write('\b\b\b');
      process.stdout.write(this._getFrame());
    }, 80);
  }

  _getFrame() {
    const frame = this.frames[this.frameIndex % this.frames.length];
    this.frameIndex++;
    return `${chalk.cyan(frame)} ${this.text}`;
  }

  succeed(message) {
    this.stop();
    process.stdout.write('\b\b\b');
    console.log(`${chalk.green('✔')} ${chalk.green(message)}`);
  }

  fail(message) {
    this.stop();
    process.stdout.write('\b\b\b');
    console.log(`${chalk.red('✖')} ${chalk.red(message)}`);
  }

  warn(message) {
    this.stop();
    process.stdout.write('\b\b\b');
    console.log(`${chalk.yellow('⚠')} ${chalk.yellow(message)}`);
  }

  stop() {
    if (this.interval) {
      clearInterval(this.interval);
      this.interval = null;
    }
  }

  info(message) {
    this.stop();
    console.log(`${chalk.blue('ℹ')} ${message}`);
  }
}

// 进度阶段定义
const PHASES = [
  { id: 'load', label: '加载数据', pattern: /\[1\/5\]/ },
  { id: 'aggregate', label: '聚合时序', pattern: /\[2\/5\]/ },
  { id: 'fingerprint', label: '提取节律', pattern: /\[3\/5\]/ },
  { id: 'detect', label: '检测异常', pattern: /\[4\/5\]/ },
  { id: 'report', label: '生成报告', pattern: /\[5\/5\]/ },
];

// 检查 Python 环境
function checkPythonEnvironment() {
  return new Promise((resolve, reject) => {
    const proc = spawn('python', ['--version'], { shell: true });
    let output = '';
    proc.stdout.on('data', (data) => { output += data.toString(); });
    proc.stderr.on('data', (data) => { output += data.toString(); });
    proc.on('close', (code) => {
      if (code === 0) {
        resolve(output.trim());
      } else {
        reject(new Error('Python 环境不可用'));
      }
    });
  });
}

// 运行 Python 分析（带进度跟踪）
function runPythonAnalysis(args, options) {
  return new Promise((resolve, reject) => {
    const pythonScript = join(__dirname, 'src', 'cli_wrapper.py');
    const proc = spawn('python', [pythonScript, ...args], {
      shell: true,
      cwd: __dirname
    });

    let stdout = '';
    let stderr = '';
    let currentPhaseIndex = -1;
    const spinner = new SimpleSpinner('初始化...');

    // 进度更新函数
    const updateProgress = (line) => {
      for (let i = 0; i < PHASES.length; i++) {
        if (PHASES[i].pattern.test(line)) {
          if (i !== currentPhaseIndex) {
            currentPhaseIndex = i;
            spinner.text = PHASES[i].label + '...';
          }
          return true;
        }
      }
      return false;
    };

    // 处理 stdout
    proc.stdout.on('data', (data) => {
      const text = data.toString();
      stdout += text;

      // 在 verbose 模式下输出详细信息
      if (options.verbose) {
        process.stdout.write(text);
      }

      // 检测进度阶段
      const lines = text.split('\n');
      for (const line of lines) {
        if (line.includes('[1/5]') || line.includes('[2/5]') ||
            line.includes('[3/5]') || line.includes('[4/5]') ||
            line.includes('[5/5]')) {
          updateProgress(line);
        }
      }
    });

    // 处理 stderr（包含错误信息）
    proc.stderr.on('data', (data) => {
      const text = data.toString();
      stderr += text;
      // 在 verbose 模式下输出错误
      if (options.verbose) {
        process.stderr.write(chalk.gray(text));
      }
    });

    proc.on('close', (code) => {
      spinner.stop();
      if (code === 0) {
        // 输出非 verbose 模式下的摘要
        if (!options.verbose) {
          // 提取关键信息
          const summaryMatch = stdout.match(/分析完成![\s\S]*?={50}/);
          if (summaryMatch) {
            console.log('');
            console.log(chalk.bold('─'.repeat(50)));
            console.log(chalk.green('分析完成!'));
            console.log(chalk.bold('─'.repeat(50)));

            // 解析输出路径
            const outputMatch = stdout.match(/报告文件:\s*(.+)/);
            const recordsMatch = stdout.match(/记录总数:\s*(\d+)/);
            const deptMatch = stdout.match(/科室数量:\s*(\d+)/);
            const anomalyMatch = stdout.match(/异常数量:\s*(\d+)/);
            const rangeMatch = stdout.match(/数据范围:\s*(.+)/);

            if (outputMatch) console.log(`${chalk.blue('→')} 报告文件: ${chalk.bold(outputMatch[1].trim())}`);
            if (recordsMatch) console.log(`${chalk.blue('→')} 记录总数: ${recordsMatch[1]}`);
            if (deptMatch) console.log(`${chalk.blue('→')} 科室数量: ${deptMatch[1]}`);
            if (anomalyMatch) {
              const count = parseInt(anomalyMatch[1]);
              if (count > 0) {
                console.log(`${chalk.yellow('→')} 异常数量: ${chalk.yellow(count)}`);
              } else {
                console.log(`${chalk.blue('→')} 异常数量: ${count}`);
              }
            }
            if (rangeMatch) console.log(`${chalk.blue('→')} 数据范围: ${rangeMatch[1].trim()}`);
          }
        }
        resolve(stdout);
      } else {
        reject(new Error(stderr || `Python 进程退出码: ${code}`));
      }
    });

    proc.on('error', (err) => {
      spinner.stop();
      reject(new Error(`启动 Python 进程失败: ${err.message}`));
    });

    // 启动进度条
    spinner.start();
  });
}

// 解析命令行参数
function parseArgs(argv) {
  const options = {
    input: null,
    output: 'output/report.html',
    format: 'html',
    baseline: 3,
    deptTypes: null,
    noLlm: false,
    verbose: false
  };

  for (let i = 2; i < argv.length; i++) {
    const arg = argv[i];

    if (arg === '--input' && i + 1 < argv.length) {
      options.input = argv[++i];
    } else if (arg === '--output' && i + 1 < argv.length) {
      options.output = argv[++i];
    } else if (arg === '--format' && i + 1 < argv.length) {
      options.format = argv[++i].toLowerCase();
    } else if (arg === '--baseline' && i + 1 < argv.length) {
      options.baseline = parseInt(argv[++i], 10);
    } else if (arg === '--dept-types' && i + 1 < argv.length) {
      options.deptTypes = argv[++i];
    } else if (arg === '--no-llm') {
      options.noLlm = true;
    } else if (arg === '--verbose') {
      options.verbose = true;
    } else if (arg === '--help' || arg === '-h') {
      printHelp();
      process.exit(0);
    } else if (arg === '--version' || arg === '-v') {
      console.log(chalk.blue('department-rhythm-detector v0.1.0'));
      process.exit(0);
    }
  }

  return options;
}

// 打印帮助信息（彩色）
function printHelp() {
  console.log(`
${chalk.bold(chalk.cyan('科室睡眠苏醒节律异常检测系统'))} CLI

${chalk.bold('用法:')}
  ${chalk.gray('$')} ${chalk.green('node cli.js')} ${chalk.yellow('--input <file>')} [options]

${chalk.bold('选项:')}
  ${chalk.yellow('--input <path>')}      输入 HIS 操作日志文件 (CSV/JSON/Excel)
  ${chalk.yellow('--output <path>')}     输出报告路径 (默认: output/report.html)
  ${chalk.yellow('--format <type>')}     输出格式: html, markdown, json (默认: html)
  ${chalk.yellow('--baseline <months>')} 基线月数 (默认: 3)
  ${chalk.yellow('--dept-types <path>')} 科室类型映射文件 (JSON)
  ${chalk.yellow('--no-llm')}            禁用 LLM 报告生成
  ${chalk.yellow('--verbose')}           显示详细输出
  ${chalk.yellow('--help, -h')}          显示帮助信息
  ${chalk.yellow('--version, -v')}       显示版本信息

${chalk.bold('示例:')}
  ${chalk.gray('$')} ${chalk.green('node cli.js')} ${chalk.yellow('--input data/sample_his_log.csv')}
  ${chalk.gray('$')} ${chalk.green('node cli.js')} ${chalk.yellow('--input data/sample_his_log.csv')} ${chalk.yellow('--no-llm')} ${chalk.yellow('--format json')}
  ${chalk.gray('$')} ${chalk.green('node cli.js')} ${chalk.yellow('--input data/sample_his_log.csv')} ${chalk.yellow('--baseline 6')} ${chalk.yellow('--verbose')}
  `.trim());
}

// 构建 Python CLI 参数
function buildPythonArgs(options) {
  const args = [];

  args.push('--input', options.input);
  args.push('--output', options.output);
  args.push('--format', options.format);
  args.push('--baseline', options.baseline.toString());

  if (options.deptTypes) {
    args.push('--dept-types', options.deptTypes);
  }

  if (options.noLlm) {
    args.push('--no-llm');
  }

  if (options.verbose) {
    args.push('--verbose');
  }

  return args;
}

// 打印横幅
function printBanner() {
  console.log(chalk.bold(chalk.cyan(`
╔══════════════════════════════════════════════════════╗
║   科室睡眠苏醒节律异常检测系统                         ║
║   Department Activity Rhythm Anomaly Detector         ║
╚══════════════════════════════════════════════════════╝
  `.trim())));
}

// 主函数
async function main() {
  const options = parseArgs(process.argv);

  // 打印横幅
  printBanner();

  // 检查必需参数
  if (!options.input) {
    console.error(`${chalk.red('错误:')} 必须指定 ${chalk.yellow('--input')} 参数`);
    console.error(`${chalk.gray('使用')} ${chalk.green('--help')} ${chalk.gray('查看帮助信息')}`);
    process.exit(1);
  }

  // 检查输入文件是否存在
  const inputPath = resolve(options.input);
  if (!existsSync(inputPath)) {
    console.error(`${chalk.red('错误:')} 输入文件不存在: ${chalk.yellow(inputPath)}`);
    console.error(`${chalk.gray('请检查文件路径是否正确')}`);
    process.exit(1);
  }

  // 检查输出格式
  if (!['html', 'markdown', 'json'].includes(options.format)) {
    console.error(`${chalk.red('错误:')} 无效的输出格式`);
    console.error(`${chalk.gray('支持的格式:')} ${chalk.green('html')}, ${chalk.green('markdown')}, ${chalk.green('json')}`);
    process.exit(1);
  }

  // 检查 Python 环境
  try {
    const pythonVersion = await checkPythonEnvironment();
    console.log(`${chalk.green('✔')} 检测到 Python 环境: ${chalk.blue(pythonVersion)}`);
  } catch (err) {
    console.error(`${chalk.red('错误:')} 无法找到 Python 环境`);
    console.error(`${chalk.gray('请确保已安装 Python 3.8+')}`);
    process.exit(1);
  }

  // 显示配置摘要
  console.log('');
  console.log(`${chalk.bold('配置摘要:')}`);
  console.log(`${chalk.gray('─'.repeat(50))}`);
  console.log(`  ${chalk.blue('输入文件:')} ${options.input}`);
  console.log(`  ${chalk.blue('输出文件:')} ${options.output}`);
  console.log(`  ${chalk.blue('输出格式:')} ${options.format}`);
  console.log(`  ${chalk.blue('基线月数:')} ${options.baseline}`);
  console.log(`  ${chalk.blue('LLM 报告:')} ${options.noLlm ? chalk.yellow('禁用') : chalk.green('启用')}`);
  console.log(`  ${chalk.blue('详细输出:')} ${options.verbose ? chalk.green('启用') : chalk.gray('禁用')}`);
  console.log(chalk.gray('─'.repeat(50)));
  console.log('');

  // 构建 Python 参数
  const pythonArgs = buildPythonArgs(options);

  // 运行分析
  const spinner = new SimpleSpinner('开始分析...');
  try {
    spinner.info('启动 Python 分析引擎...');
    const result = await runPythonAnalysis(pythonArgs, options);
    spinner.succeed('分析流程完成');
    console.log('');
  } catch (err) {
    spinner.fail('分析失败');
    console.error('');
    console.error(`${chalk.red('错误:')} ${err.message}`);

    // 提供友好的错误提示
    if (err.message.includes('Python 进程退出码: 1')) {
      console.error('');
      console.error(`${chalk.yellow('提示:')} 请检查输入数据格式是否正确`);
      console.error(`${chalk.gray('支持格式: CSV, JSON, Excel')}`);
    } else if (err.message.includes('No module named')) {
      console.error('');
      console.error(`${chalk.yellow('提示:')} Python 依赖缺失，请运行:`);
      console.error(`${chalk.gray('$ pip install -r requirements.txt')}`);
    } else if (err.message.includes('Permission denied')) {
      console.error('');
      console.error(`${chalk.yellow('提示:')} 输出路径权限不足，请检查目录写权限`);
    }

    if (options.verbose) {
      console.error('');
      console.error(chalk.gray('详细错误信息已在上方输出'));
    }

    process.exit(1);
  }
}

// 运行
main().catch((err) => {
  console.error(`${chalk.red('未处理的错误:')} ${err.message}`);
  process.exit(1);
});