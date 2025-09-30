"""CLI entry point for HeadAgency."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import os
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .agency import HeadAgency, HeadAgencyConfig
from .cli_args import add_key_env_argument, add_user_request_arguments
from .config import DEFAULT_KEY_PATH, DEFAULT_PROMPT_PATH, read_api_key, read_prompt
from .prompt_template import (
    PromptTemplateSections,
    build_request_context,
    load_user_request_text,
    parse_prompt_template,
    render_template,
)
from .llm_client import LLMClient
from .logging_utils import configure_logging
from .research_metadata import DEFAULT_RESEARCH_LABELS, ResearchMetadata, extract_research_metadata
from .research_plan import ResearchStep, extract_research_plan, format_plan_json
from .execution import load_dataset, np, pd


REQUEST_HEADING = "### 사용자 요청"
BRANCH_PATTERN = re.compile(r"선택한\s*branch\s*[:=]\s*(\d+)")
JSON_BLOCK_PATTERN = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
PYTHON_BLOCK_PATTERN = re.compile(r"^```(?:python)?\s*(.*?)\s*```$", re.DOTALL)


def _parse_json_response(text: str) -> Optional[dict]:
    """Attempt to parse *text* as JSON, handling fenced blocks."""

    stripped = text.strip()
    fence_match = JSON_BLOCK_PATTERN.match(stripped)
    if fence_match:
        stripped = fence_match.group(1).strip()

    decoder = json.JSONDecoder()

    try:
        obj, _ = decoder.raw_decode(stripped)
        return obj
    except json.JSONDecodeError:
        pass

    for match in re.finditer(r"[\[{]", stripped):
        try:
            obj, _ = decoder.raw_decode(stripped[match.start():])
        except json.JSONDecodeError:
            continue
        return obj

    return None


def _strip_code_block(code: str) -> str:
    """Remove fenced code blocks from *code* if present."""

    match = PYTHON_BLOCK_PATTERN.match(code.strip())
    if match:
        return match.group(1)
    return code


def _json_safe(value: Any) -> Any:
    """Best-effort conversion of *value* into JSON-serialisable objects."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, (pd.Timestamp, datetime.datetime, datetime.date)):
        return value.isoformat()

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]

    if isinstance(value, pd.Series):
        return [_json_safe(item) for item in value.tolist()]

    if isinstance(value, pd.DataFrame):
        return [_json_safe(row) for row in value.to_dict(orient='records')]

    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - defensive
            pass

    return str(value)


def _describe_scope_from_config(data_config: Optional[Dict[str, Any]]) -> Optional[str]:
    """Construct a human-readable scope string from a data config block."""

    if not data_config:
        return None

    parts: List[str] = []
    symbols = data_config.get("symbols")
    if symbols:
        if isinstance(symbols, (list, tuple)):
            symbols_text = ", ".join(str(sym) for sym in symbols)
        else:
            symbols_text = str(symbols)
        parts.append(f"심볼: {symbols_text}")

    start_date = data_config.get("start_date")
    end_date = data_config.get("end_date")
    if start_date or end_date:
        if start_date and end_date:
            parts.append(f"기간: {start_date}~{end_date}")
        elif start_date:
            parts.append(f"시작: {start_date}")
        else:
            parts.append(f"종료: {end_date}")

    data_type = data_config.get("data_type")
    if data_type:
        parts.append(f"데이터 타입: {data_type}")

    return " | ".join(parts) if parts else None




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run HeadAgency once or in interactive mode.")
    parser.add_argument("message", nargs="?", help="Optional single prompt to send to the agency")
    parser.add_argument(
        "--prompt",
        type=Path,
        default=DEFAULT_PROMPT_PATH,
        help=f"Path to the system prompt file (default: {DEFAULT_PROMPT_PATH})",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        default=DEFAULT_KEY_PATH,
        help=f"Path to the fallback API key file (default: {DEFAULT_KEY_PATH})",
    )
    add_key_env_argument(parser)
    add_user_request_arguments(parser, label="user request")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature passed to the LLM",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override (defaults to the client default)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=int(os.getenv("HEAD_AGENCY_MAX_DEPTH", "20")),
        help="Maximum recursive branch depth before stopping (env: HEAD_AGENCY_MAX_DEPTH)",
    )
    return parser


def create_agency(
    prompt_path: Path,
    key_path: Path,
    *,
    key_env: str,
    temperature: float,
    model: Optional[str],
    user_request: Optional[str] = None,
    request_heading: str = REQUEST_HEADING,
) -> HeadAgency:
    template_text = read_prompt(prompt_path)
    sections: PromptTemplateSections = parse_prompt_template(template_text)
    context = build_request_context(user_request, heading=request_heading)
    system_template = sections.system or ""
    api_key = read_api_key(key_path, env_var=key_env)
    llm_client = LLMClient(api_key=api_key, agency_name="HeadAgency")
    config = HeadAgencyConfig(
        system_template=system_template,
        temperature=temperature,
        model=model,
        user_template=sections.user,
        prompt_context=context,
    )
    # Pre-render the system template with static context to ensure template errors surface early.
    render_template(system_template, context)
    return HeadAgency(llm_client, config)


def handle_branch_result(
    response: str,
    *,
    agency: HeadAgency,
    original_message: str,
    key_file: Path,
    key_env: str,
    temperature: float,
    model: Optional[str],
    user_request: Optional[str],
    depth: int = 0,
    max_depth: int = 20,
) -> None:
    if depth >= max_depth:
        return

    match = BRANCH_PATTERN.search(response)
    if not match:
        return

    branch = match.group(1)
    if branch == "1":
        instruction = extract_research_metadata(response)
        research_output = run_research_branch(
            original_message=original_message,
            head_response=response,
            key_file=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            user_request=user_request,
            instruction=instruction,
        )
        if not research_output:
            return

        agency.add_progress_entry("ResearchAgency", research_output.display_text)

        plan_steps = research_output.plan_steps or []
        if not plan_steps:
            plan_steps = [
                ResearchStep(
                    id=1,
                    name="기본",
                    description="리서치 결과를 기반으로 추가 실행 계획을 수립합니다.",
                    input="리서치 결과 텍스트",
                )
            ]

        if instruction and not instruction.scope:
            candidate_scope = _describe_scope_from_config(
                plan_steps[0].data_config if plan_steps else None
            )
            if candidate_scope:
                instruction.scope = candidate_scope

        step_results: List[dict] = []
        aggregated_snippets: List[str] = []
        for step in plan_steps:
            runner_output = run_research_runner_step(
                original_message=original_message,
                step=step,
                accumulated_results=step_results,
                data_config=step.data_config,
                instruction=instruction,
                key_file=key_file,
                key_env=key_env,
                temperature=temperature,
                model=model,
                user_request=user_request,
            )
            output_payload = None
            snippet = f"Step {step.id}: 실행 결과가 제공되지 않았습니다."
            if runner_output:
                output_payload = runner_output.data if runner_output.data is not None else runner_output.raw_text
                if runner_output.data:
                    candidate = runner_output.data.get("simulated_result") or runner_output.data.get("summary")
                    if isinstance(candidate, str) and candidate.strip():
                        snippet = f"Step {step.id}: {candidate.strip()}"
                    else:
                        snippet = f"Step {step.id}: {runner_output.raw_text.strip()}"
                elif runner_output.execution_result and isinstance(runner_output.execution_result, dict):
                    error_message = runner_output.execution_result.get("error")
                    if isinstance(error_message, str) and error_message.strip():
                        snippet = f"Step {step.id}: 오류 - {error_message.strip()}"
                    else:
                        snippet = f"Step {step.id}: {runner_output.raw_text.strip()}"
                else:
                    snippet = f"Step {step.id}: {runner_output.raw_text.strip()}"
            step_results.append({
                "step": step.as_dict(),
                "output": _json_safe(output_payload),
                "execution_stdout": runner_output.execution_stdout if runner_output else None,
                "execution_result": _json_safe(runner_output.execution_result) if runner_output else None,
            })
            aggregated_snippets.append(snippet)

        plan_json = research_output.plan_json if research_output.plan_json else format_plan_json(plan_steps)
        plan_payload = json.loads(plan_json) if plan_json else [step.as_dict() for step in plan_steps]
        summary_payload = json.dumps(
            {
                "plan": _json_safe(plan_payload),
                "runner_results": _json_safe(step_results),
                "combined_result": "\n".join(aggregated_snippets),
            },
            ensure_ascii=False,
            indent=2,
        )


        summary_result = run_research_summary_branch(
            original_message=original_message,
            summary_payload=summary_payload,
            key_file=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            user_request=user_request,
        )
        if summary_result:
            agency.add_progress_entry("ResearchSummaryAgency", summary_result)

        follow_up = agency.respond(original_message)
        print(f"HeadAgency > {follow_up}\n")
        handle_branch_result(
            follow_up,
            agency=agency,
            original_message=original_message,
            key_file=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            user_request=user_request,
            depth=depth + 1,
            max_depth=max_depth,
        )
        return
    elif branch == "2":
        result = run_backtest_branch(
            original_message=original_message,
            head_response=response,
            key_file=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            user_request=user_request,
        )
        label = "BacktestAgency"
    else:
        return

    if not result:
        return

    agency.add_progress_entry(label, result)

    follow_up = agency.respond(original_message)
    print(f"HeadAgency > {follow_up}\n")
    handle_branch_result(
        follow_up,
        agency=agency,
        original_message=original_message,
        key_file=key_file,
        key_env=key_env,
        temperature=temperature,
        model=model,
        user_request=user_request,
        depth=depth + 1,
        max_depth=max_depth,
    )


@dataclass
class ResearchBranchOutput:
    display_text: str
    plan_steps: List[ResearchStep]
    plan_json: Optional[str]


@dataclass
class RunnerStepOutput:
    raw_text: str
    data: Optional[dict]
    execution_stdout: Optional[str] = None
    execution_result: Optional[dict] = None


RUNNER_MAX_ATTEMPTS = 3
BACKTEST_MAX_ATTEMPTS = 3


ALLOWED_BUILTINS = {
    'abs': abs,
    'enumerate': enumerate,
    'bool': bool,
    'dict': dict,
    'float': float,
    'int': int,
    'list': list,
    'len': len,
    'max': max,
    'min': min,
    'print': print,
    'range': range,
    'set': set,
    'str': str,
    'object': object,
    'round': round,
    'sum': sum,
    'sorted': sorted,
    '__import__': __import__,
    'tuple': tuple,
    'zip': zip,
    'Exception': Exception,
    'ValueError': ValueError,
    'KeyError': KeyError,
    'TypeError': TypeError,
}


def _coerce_to_dict(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, (list, tuple)):
        return {str(i): item for i, item in enumerate(value)}
    return {'value': value}


def execute_runner_code(
    code: str,
    *,
    step_config: Optional[Dict[str, Any]] = None,
    step_payload: Optional[Dict[str, Any]] = None,
    previous_results: Optional[List[dict]] = None,
    instruction_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[dict]]:
    env_globals = {
        '__builtins__': ALLOWED_BUILTINS,
        'load_dataset': load_dataset,
        'pd': pd,
        'np': np,
        'step_config': step_config or {},
    }
    if step_payload:
        env_globals['current_step'] = step_payload
    elif step_config is not None:
        env_globals['current_step'] = {'data_config': step_config}
    if previous_results is not None:
        env_globals['previous_results'] = previous_results
    if instruction_metadata is not None:
        env_globals['instruction_metadata'] = instruction_metadata
    env_locals: dict[str, object] = {}
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            exec(code, env_globals, env_locals)
    except Exception as exc:  # pragma: no cover - safeguard
        trace = traceback.format_exc()
        error_payload = {'error': str(exc), 'traceback': trace}
        return buffer.getvalue() + '\nERROR: {}\n'.format(exc), error_payload

    result_obj = (
        env_locals.get('result')
        or env_globals.get('result')
        or env_locals.get('result_summary')
        or env_globals.get('result_summary')
    )
    result_dict = _coerce_to_dict(result_obj)
    return buffer.getvalue(), result_dict


def execute_backtest_code(
    code: str,
    *,
    user_message: Optional[str] = None,
) -> Tuple[str, Optional[dict], Optional[dict]]:
    """Execute *code* produced by BacktestAgency and return the raw result dict."""

    env_globals: Dict[str, Any] = {
        '__builtins__': ALLOWED_BUILTINS,
        'globals': lambda: env_globals,
        'load_dataset': load_dataset,
        'pd': pd,
        'np': np,
        'json': json,
        'result': None,
        'user_message': user_message or "",
    }
    if not hasattr(pd.Series, "iteritems"):
        setattr(pd.Series, "iteritems", pd.Series.items)  # pandas>=2 compatibility
    env_locals: Dict[str, Any] = {}
    buffer = io.StringIO()
    original_tz_localize = pd.DatetimeIndex.tz_localize
    original_series_tz_localize = pd.Series.tz_localize

    def _safe_tz_localize(self, tz=None, *args, **kwargs):
        if tz is not None and getattr(self, 'tz', None) is not None:
            return self.tz_convert(tz)
        return original_tz_localize(self, tz, *args, **kwargs)

    pd.DatetimeIndex.tz_localize = _safe_tz_localize  # type: ignore[assignment]
    def _safe_series_tz_localize(series, tz=None, *args, **kwargs):
        index = series.index
        if isinstance(index, pd.DatetimeIndex) and tz is not None:
            if getattr(index, 'tz', None) is not None:
                new_index = index.tz_convert(tz)
            else:
                new_index = index.tz_localize(tz, *args, **kwargs)
            return series.set_axis(new_index)
        return original_series_tz_localize(series, tz, *args, **kwargs)

    pd.Series.tz_localize = _safe_series_tz_localize  # type: ignore[assignment]
    try:
        with contextlib.redirect_stdout(buffer):
            exec(code, env_globals, env_locals)
    except Exception as exc:  # pragma: no cover - safeguard
        trace = traceback.format_exc()
        error_payload = {'error': str(exc), 'traceback': trace}
        return buffer.getvalue(), None, error_payload
    finally:
        pd.DatetimeIndex.tz_localize = original_tz_localize  # type: ignore[assignment]
        pd.Series.tz_localize = original_series_tz_localize  # type: ignore[assignment]

    result_obj = env_locals.get('result') if 'result' in env_locals else env_globals.get('result')
    if result_obj is None:
        return buffer.getvalue(), None, {'error': "코드가 'result' 변수를 생성하지 않았습니다."}
    if not isinstance(result_obj, dict):
        return buffer.getvalue(), None, {
            'error': f"'result' 변수가 dict 타입이 아닙니다 (type={type(result_obj).__name__})."
        }
    return buffer.getvalue(), result_obj, None


def _format_backtest_summary(
    *,
    stats: Optional[Mapping[str, Any]],
    funding: Optional[Mapping[str, Any]],
    parameters: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    strategy_name = parameters.get('strategy_name') or 'strategy'
    lines.append(f"전략: {strategy_name}")

    symbols = parameters.get('symbols')
    if symbols:
        if isinstance(symbols, (list, tuple, set)):
            symbols_text = ", ".join(str(sym) for sym in symbols)
        else:
            symbols_text = str(symbols)
        lines.append(f"심볼: {symbols_text}")

    start_date = parameters.get('start_date')
    end_date = parameters.get('end_date')
    if start_date or end_date:
        lines.append(f"기간: {start_date or '?'} ~ {end_date or '?'}")

    if stats:
        def _fmt(metric: str, suffix: str = "") -> Optional[str]:
            value = stats.get(metric) if isinstance(stats, Mapping) else None
            if value is None:
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            suffix_text = suffix or ""
            return f"{metric}: {number:.2f}{suffix_text}"

        formatted_metrics = [
            _fmt('Total Return [%]', '%'),
            _fmt('Sharpe Ratio'),
            _fmt('Max Drawdown [%]', '%'),
            _fmt('Win Rate [%]', '%'),
        ]
        for metric_line in formatted_metrics:
            if metric_line:
                lines.append(metric_line)

    if funding:
        net_cost = funding.get('net_funding_cost')
        impact_pct = funding.get('funding_impact_pct')
        try:
            net_cost_value = f"{float(net_cost):,.2f}" if net_cost is not None else None
        except (TypeError, ValueError):
            net_cost_value = None
        try:
            impact_value = f"{float(impact_pct):.2f}%" if impact_pct is not None else None
        except (TypeError, ValueError):
            impact_value = None
        if net_cost_value or impact_value:
            cost_line = "펀딩 비용: "
            if net_cost_value:
                cost_line += net_cost_value
            if impact_value:
                cost_line += f" ({impact_value})"
            lines.append(cost_line)

    return "\n".join(lines)


def _run_backtest_sequential(
    *,
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    funding_rates: Optional[pd.DataFrame],
    funding_intervals: Optional[pd.DataFrame],
    init_cash: float,
    leverage: float,
    maker_fee: float,
    taker_fee: float,
    slippage: float,
    factor_name: str,
) -> dict:
    """Fallback execution when multiprocessing is unavailable."""

    from backtest_files.core.backtest.parallel_engine import run_month_backtest

    monthly_groups = weights.groupby(pd.Grouper(freq='ME'))
    warmup_hours = 72
    month_data_list: list[dict[str, Any]] = []
    month_idx = 0
    for _, month_weights in monthly_groups:
        if month_weights.empty:
            continue

        month_start = month_weights.index[0]
        month_end_actual = month_weights.index[-1]
        month_str = month_end_actual.strftime('%Y-%m')

        if month_idx > 0:
            warmup_start = month_start - pd.Timedelta(hours=warmup_hours)
            warmup_mask = (weights.index >= warmup_start) & (weights.index <= month_end_actual)
            month_weights_with_warmup = weights[warmup_mask]
            month_prices = prices[warmup_start:month_end_actual]
            month_funding_rates = None
            month_funding_intervals = None
            if isinstance(funding_rates, pd.DataFrame):
                mask = (funding_rates.index >= warmup_start) & (funding_rates.index <= month_end_actual)
                month_funding_rates = funding_rates[mask]
            if isinstance(funding_intervals, pd.DataFrame):
                mask = (funding_intervals.index >= warmup_start) & (funding_intervals.index <= month_end_actual)
                month_funding_intervals = funding_intervals[mask]
        else:
            month_weights_with_warmup = month_weights
            month_prices = prices[month_start:month_end_actual]
            month_funding_rates = None
            month_funding_intervals = None
            if isinstance(funding_rates, pd.DataFrame):
                mask = (funding_rates.index >= month_start) & (funding_rates.index <= month_end_actual)
                month_funding_rates = funding_rates[mask]
            if isinstance(funding_intervals, pd.DataFrame):
                mask = (funding_intervals.index >= month_start) & (funding_intervals.index <= month_end_actual)
                month_funding_intervals = funding_intervals[mask]

        month_data_list.append(
            {
                'month': month_str,
                'weights': month_weights_with_warmup,
                'prices': month_prices,
                'funding_rates': month_funding_rates,
                'funding_intervals': month_funding_intervals,
                'factor_name': factor_name,
                'actual_start': month_start,
                'actual_end': month_end_actual,
            }
        )
        month_idx += 1

    results: list[dict[str, Any]] = []
    for month_data in month_data_list:
        results.append(
            run_month_backtest(
                month_data,
                init_cash,
                leverage,
                maker_fee,
                taker_fee,
                slippage,
                'fixed',
            )
        )

    all_returns: list[pd.Series] = []
    all_trades: list[pd.DataFrame] = []
    all_positions: list[pd.DataFrame] = []
    total_funding_paid = 0.0
    total_funding_received = 0.0

    for result in results:
        all_returns.append(result['returns'])
        if len(result['trades']) > 0:
            all_trades.append(result['trades'])
        if len(result['positions']) > 0:
            all_positions.append(result['positions'])
        funding = result.get('funding_costs')
        if funding:
            total_funding_paid += funding.get('total_funding_paid', 0.0)
            total_funding_received += funding.get('total_funding_received', 0.0)

    returns = pd.concat(all_returns) if all_returns else pd.Series(dtype='float64')
    cumulative_returns = returns.cumsum()
    equity_curve = pd.Series(
        init_cash * (1 + cumulative_returns),
        index=cumulative_returns.index,
        name='Portfolio Value',
    ) if not cumulative_returns.empty else pd.Series(dtype='float64')

    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    positions_df = pd.concat(all_positions).sort_index() if all_positions else pd.DataFrame()

    total_return = cumulative_returns.iloc[-1] * 100 if not cumulative_returns.empty else 0.0
    sharpe = returns.mean() / returns.std() * np.sqrt(252 * 24) if returns.std() > 0 else 0.0
    cum_returns_value = 1 + cumulative_returns
    running_max = cum_returns_value.cummax() if not cum_returns_value.empty else cum_returns_value
    drawdown = (cum_returns_value - running_max) / running_max if not running_max.empty else pd.Series(dtype='float64')
    max_drawdown = drawdown.min() * 100 if not drawdown.empty else 0.0
    n_days = len(returns) / 24 if len(returns) > 0 else 0
    n_years = n_days / 365 if n_days else 0
    annualized_return = ((1 + total_return / 100) ** (1 / n_years) - 1) * 100 if n_years > 0 else 0
    calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0.0
    downside_returns = returns[returns < 0]
    downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
    sortino_ratio = (returns.mean() / downside_std * np.sqrt(252 * 24)) if downside_std > 0 else np.nan
    total_pnl = total_return / 100 * init_cash
    avg_pnl_per_trade = total_pnl / len(trades_df) if len(trades_df) > 0 else 0.0

    stats = {
        'Total Return [%]': float(total_return),
        'Sharpe Ratio': float(sharpe),
        'Sortino Ratio': float(sortino_ratio) if not np.isnan(sortino_ratio) else None,
        'Max Drawdown [%]': float(max_drawdown),
        'Calmar Ratio': float(calmar_ratio),
        'Win Rate [%]': float((returns > 0).sum() / len(returns) * 100) if len(returns) > 0 else 0,
        'Total Trades': int(len(trades_df)),
        'Avg PnL per Trade': float(avg_pnl_per_trade),
    }

    funding_costs = {
        'total_funding_paid': total_funding_paid,
        'total_funding_received': total_funding_received,
        'net_funding_cost': total_funding_received - total_funding_paid,
        'funding_impact_pct': ((total_funding_received - total_funding_paid) / init_cash) * 100,
    }

    return {
        'returns': returns,
        'cumulative_returns': cumulative_returns,
        'equity_curve': equity_curve,
        'trades': trades_df,
        'positions': positions_df,
        'stats': pd.Series(stats),
        'funding_costs': funding_costs,
        'factor_name': factor_name,
    }


def run_backtest_engine(backtest_inputs: dict) -> Tuple[Optional[dict], Optional[str], Optional[dict]]:
    """Execute the local backtest engine using *backtest_inputs* produced by BacktestAgency."""

    weights = backtest_inputs.get('weights')
    prices = backtest_inputs.get('prices')
    funding_rates = backtest_inputs.get('funding_rates')
    funding_intervals = backtest_inputs.get('funding_intervals')
    parameters = dict(backtest_inputs.get('parameters') or {})

    if not isinstance(weights, pd.DataFrame) or weights.empty:
        return None, None, {'error': "result['weights']가 유효한 DataFrame이어야 합니다."}
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        return None, None, {'error': "result['prices']가 유효한 DataFrame이어야 합니다."}

    if 'start_date' not in parameters and not weights.empty:
        parameters['start_date'] = str(weights.index.min())
    if 'end_date' not in parameters and not weights.empty:
        parameters['end_date'] = str(weights.index.max())
    parameters.setdefault('strategy_name', 'strategy')
    parameters.setdefault('initial_capital', 10_000_000)
    parameters.setdefault('leverage', 1.0)
    parameters.setdefault('maker_fee', 0.0002)
    parameters.setdefault('taker_fee', 0.0004)
    parameters.setdefault('slippage', 0.0005)
    parameters.setdefault('n_workers', 1)

    def _as_float(key: str, default: float = 0.0) -> float:
        raw = parameters.get(key, default)
        return float(raw)

    try:
        init_cash = _as_float('initial_capital', 10_000_000)
        leverage = _as_float('leverage', 1.0)
        maker_fee = _as_float('maker_fee', 0.0002)
        taker_fee = _as_float('taker_fee', 0.0004)
        slippage = _as_float('slippage', 0.0005)
        n_workers = int(parameters.get('n_workers', 1))
        n_workers = max(1, n_workers)
    except (TypeError, ValueError) as exc:
        return None, None, {'error': f"백테스트 파라미터 변환 오류: {exc}"}

    factor_name = str(parameters.get('strategy_name', 'strategy'))
    output_dir = parameters.get('output_dir')
    auto_save = bool(parameters.get('auto_save', False))

    backtest_root = Path(__file__).resolve().parents[2] / "backtest_files"
    if str(backtest_root) not in sys.path:
        sys.path.insert(0, str(backtest_root))

    try:
        from backtest_files.core.backtest.parallel_engine import run_simple_parallel_backtest

        engine_results = run_simple_parallel_backtest(
            weights=weights,
            prices=prices,
            funding_rates=funding_rates if isinstance(funding_rates, pd.DataFrame) else None,
            funding_intervals=funding_intervals if isinstance(funding_intervals, pd.DataFrame) else None,
            init_cash=init_cash,
            leverage=leverage,
            maker_fee=maker_fee,
            taker_fee=taker_fee,
            slippage=slippage,
            n_workers=n_workers,
            factor_name=factor_name,
            output_dir=output_dir,
            auto_save=auto_save,
        )
    except PermissionError as exc:
        engine_results = _run_backtest_sequential(
            weights=weights,
            prices=prices,
            funding_rates=funding_rates,
            funding_intervals=funding_intervals,
            init_cash=init_cash,
            leverage=leverage,
            maker_fee=maker_fee,
            taker_fee=taker_fee,
            slippage=slippage,
            factor_name=factor_name,
        )
    except Exception as exc:  # pragma: no cover - runtime safeguard
        trace = traceback.format_exc()
        return None, None, {'error': str(exc), 'traceback': trace}

    stats = None
    raw_stats = engine_results.get('stats') if isinstance(engine_results, dict) else None
    if isinstance(raw_stats, pd.Series):
        stats = raw_stats.to_dict()
    elif isinstance(raw_stats, Mapping):
        stats = dict(raw_stats)

    funding = engine_results.get('funding_costs') if isinstance(engine_results, dict) else None
    summary_text = _format_backtest_summary(
        stats=stats,
        funding=funding if isinstance(funding, Mapping) else None,
        parameters=parameters,
    )
    return engine_results, summary_text, None

def run_research_branch(
    *,
    original_message: str,
    head_response: str,
    key_file: Path,
    key_env: str,
    temperature: float,
    model: Optional[str],
    user_request: Optional[str],
    instruction: Optional[ResearchMetadata] = None,
) -> Optional[ResearchBranchOutput]:
    try:
        from research_agency.main import (
            REQUEST_HEADING as RESEARCH_REQUEST_HEADING,
            create_agency as create_research_agency,
        )
        from research_agency.config import DEFAULT_PROMPT_PATH as RESEARCH_PROMPT_PATH

        research_agency = create_research_agency(
            prompt_path=RESEARCH_PROMPT_PATH,
            key_path=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            user_request=user_request,
            request_heading=RESEARCH_REQUEST_HEADING,
        )
        result = research_agency.respond(head_response, context=original_message)
        plan_steps = extract_research_plan(result) or []
        plan_json = format_plan_json(plan_steps) if plan_steps else None
        header = instruction.format_header(DEFAULT_RESEARCH_LABELS) if instruction else None
        output = f"{header}\n{result}" if header else result
        print("\n[ResearchAgency]\n" + output)
        return ResearchBranchOutput(
            display_text=output,
            plan_steps=plan_steps,
            plan_json=plan_json,
        )
    except Exception as exc:  # pragma: no cover - runtime safety net
        print(
            f"[HeadAgency] Failed to run ResearchAgency branch: {exc}",
            file=sys.stderr,
        )
        return None


def run_research_runner_step(
    *,
    original_message: str,
    step: ResearchStep,
    accumulated_results: List[dict],
    data_config: Optional[Dict[str, Any]],
    instruction: Optional[ResearchMetadata],
    key_file: Path,
    key_env: str,
    temperature: float,
    model: Optional[str],
    user_request: Optional[str],
) -> Optional[RunnerStepOutput]:
    try:
        from research_runner_agency.main import (
            REQUEST_HEADING as RUNNER_REQUEST_HEADING,
            create_agency as create_runner_agency,
        )
        from research_runner_agency.config import DEFAULT_PROMPT_PATH as RUNNER_PROMPT_PATH

        runner_agency = create_runner_agency(
            prompt_path=RUNNER_PROMPT_PATH,
            key_path=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            provider=os.getenv("RESEARCH_RUNNER_PROVIDER", "grok"),
            user_request=user_request,
            request_heading=RUNNER_REQUEST_HEADING,
        )
        base_context = {
            "original_goal": original_message,
            "current_step": step.as_dict(),
            "previous_results": accumulated_results,
        }
        current_step_payload = step.as_dict()
        derived_scope = _describe_scope_from_config(data_config)
        if data_config:
            base_context["data_config"] = data_config
        instruction_payload = None
        if instruction and instruction.has_data():
            instruction_payload = {
                "scope": instruction.scope,
                "factors": instruction.factors,
                "timeframe": instruction.timeframe,
            }
        if derived_scope:
            if instruction_payload is None:
                instruction_payload = {}
            if not instruction_payload.get("scope"):
                instruction_payload["scope"] = derived_scope
        if instruction_payload:
            base_context["instruction_metadata"] = instruction_payload

        last_output: Optional[RunnerStepOutput] = None
        last_runner_payload: Optional[Dict[str, Any]] = None
        last_raw_response = ""
        last_execution_stdout: Optional[str] = None
        last_execution_result: Optional[Dict[str, Any]] = None

        for attempt in range(RUNNER_MAX_ATTEMPTS):
            attempt_context = dict(base_context)
            attempt_context["attempt_index"] = attempt + 1
            attempt_context["max_attempts"] = RUNNER_MAX_ATTEMPTS
            if (
                attempt > 0
                and isinstance(last_execution_result, dict)
                and last_execution_result.get("error")
            ):
                error_context: Dict[str, Any] = {
                    "message": last_execution_result.get("error"),
                    "stdout": last_execution_stdout,
                }
                traceback_text = last_execution_result.get("traceback")
                if traceback_text:
                    error_context["traceback"] = traceback_text
                if last_runner_payload and isinstance(last_runner_payload, dict):
                    error_context["previous_code"] = last_runner_payload.get("code")
                    error_context["previous_summary"] = last_runner_payload.get("summary")
                if last_raw_response:
                    error_context["raw_response"] = last_raw_response
                attempt_context["last_error"] = error_context

            safe_context = _json_safe(attempt_context)
            context_payload = json.dumps(safe_context, ensure_ascii=False, indent=2)
            guidance_lines = [
                "아래 JSON은 현재 실행할 스텝과 이전 결과입니다.",
                "이 정보를 참고하여 코드를 생성하세요.",
            ]
            if attempt > 0:
                guidance_lines.append(
                    "재시도 중입니다. 'last_error'에 기록된 오류를 반드시 해결한 코드만 제출하세요."
                )
            runner_message = "\n".join(guidance_lines) + "\n" + context_payload

            result_text = runner_agency.respond(runner_message, context=original_message)
            print("\n[ResearchRunnerAgency]\n" + result_text)
            parsed = _parse_json_response(result_text)
            parsed_payload = parsed if isinstance(parsed, dict) else None

            execution_stdout = None
            execution_result: Optional[Dict[str, Any]] = None
            if not parsed_payload:
                execution_result = {
                    "error": "Runner response was not valid JSON; skipping execution.",
                }
            else:
                code = parsed_payload.get('code')
                if code:
                    cleaned_code = _strip_code_block(code)
                    execution_stdout, execution_result = execute_runner_code(
                        cleaned_code,
                        step_config=data_config or {},
                        step_payload=current_step_payload,
                        previous_results=accumulated_results,
                        instruction_metadata=instruction_payload,
                    )
                else:
                    execution_result = {
                        "error": "Runner response missing 'code' field; skipping execution.",
                    }

            output = RunnerStepOutput(
                raw_text=result_text,
                data=parsed_payload,
                execution_stdout=execution_stdout,
                execution_result=execution_result,
            )

            last_output = output
            last_runner_payload = parsed_payload
            last_raw_response = result_text
            last_execution_stdout = execution_stdout
            last_execution_result = execution_result

            has_error = isinstance(execution_result, dict) and execution_result.get("error")
            if not has_error:
                return output

        return last_output
    except Exception as exc:  # pragma: no cover - runtime safety net
        print(
            f"[HeadAgency] Failed to run ResearchRunnerAgency branch: {exc}",
            file=sys.stderr,
        )
        return None




def run_research_summary_branch(
    *,
    original_message: str,
    summary_payload: str,
    key_file: Path,
    key_env: str,
    temperature: float,
    model: Optional[str],
    user_request: Optional[str],
) -> Optional[str]:
    try:
        from research_summary_agency.main import (
            REQUEST_HEADING as SUMMARY_REQUEST_HEADING,
            create_agency as create_summary_agency,
        )
        from research_summary_agency.config import (
            DEFAULT_PROMPT_PATH as SUMMARY_PROMPT_PATH,
        )

        summary_agency = create_summary_agency(
            prompt_path=SUMMARY_PROMPT_PATH,
            key_path=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            user_request=user_request,
            request_heading=SUMMARY_REQUEST_HEADING,
        )
        result = summary_agency.respond(summary_payload, context=original_message)
        print("\n[ResearchSummaryAgency]\n" + result)
        return result
    except Exception as exc:  # pragma: no cover - runtime safety net
        print(
            f"[HeadAgency] Failed to run ResearchSummaryAgency branch: {exc}",
            file=sys.stderr,
        )
        return None




def run_backtest_branch(
    *,
    original_message: str,
    head_response: str,
    key_file: Path,
    key_env: str,
    temperature: float,
    model: Optional[str],
    user_request: Optional[str],
) -> Optional[str]:
    try:
        from backtest_agency.main import (
            REQUEST_HEADING as BACKTEST_REQUEST_HEADING,
            create_agency as create_backtest_agency,
        )
        from backtest_agency.config import DEFAULT_PROMPT_PATH as BACKTEST_PROMPT_PATH

        backtest_agency = create_backtest_agency(
            prompt_path=BACKTEST_PROMPT_PATH,
            key_path=key_file,
            key_env=key_env,
            temperature=temperature,
            model=model,
            user_request=user_request,
            request_heading=BACKTEST_REQUEST_HEADING,
        )
        backtest_instruction = _parse_json_response(head_response)
        if isinstance(backtest_instruction, dict):
            payload = dict(backtest_instruction)
        else:
            payload = {"raw_instruction": head_response}

        payload.setdefault("original_goal", original_message)

        last_error_info: Optional[Dict[str, Any]] = None
        final_text: Optional[str] = None

        for attempt in range(BACKTEST_MAX_ATTEMPTS):
            attempt_payload = dict(payload)
            attempt_payload['attempt_index'] = attempt + 1
            attempt_payload['max_attempts'] = BACKTEST_MAX_ATTEMPTS
            if last_error_info:
                attempt_payload['last_error'] = last_error_info

            message_text = json.dumps(attempt_payload, ensure_ascii=False, indent=2)
            result = backtest_agency.respond(message_text, context=original_message)
            print("\n[BacktestAgency]\n" + result)

            parsed = _parse_json_response(result)
            final_text = result

            if not isinstance(parsed, dict):
                last_error_info = {
                    'stage': 'response_format',
                    'error': 'BacktestAgency 응답이 JSON 형식이 아닙니다.',
                    'raw_response': result,
                }
                continue

            summary_field = parsed.get('summary')
            summary_lines: List[str] = []
            if isinstance(summary_field, list):
                summary_lines = [str(item).strip() for item in summary_field if str(item).strip()]
            elif isinstance(summary_field, str) and summary_field.strip():
                summary_lines = [summary_field.strip()]

            execution_plan = parsed.get('execution_plan')
            code_block = parsed.get('code')

            code_stdout = ""
            plan_dict: Optional[dict] = None
            code_error: Optional[dict] = None
            engine_summary: Optional[str] = None
            engine_error: Optional[dict] = None

            if isinstance(code_block, str) and code_block.strip():
                cleaned_code = _strip_code_block(code_block)
                code_stdout, plan_dict, code_error = execute_backtest_code(
                    cleaned_code,
                    user_message=message_text,
                )
                if plan_dict and not code_error:
                    if 'error' in plan_dict and plan_dict['error']:
                        code_error = {'error': str(plan_dict['error'])}
                    else:
                        _, engine_summary, engine_error = run_backtest_engine(plan_dict)

            sections: List[str] = []
            if summary_lines:
                summary_text = "\n".join(f"- {line}" for line in summary_lines)
                sections.append("[요약]\n" + summary_text)

            if isinstance(execution_plan, str) and execution_plan.strip():
                sections.append("[실행 계획]\n" + execution_plan.strip())

            if code_stdout and code_stdout.strip():
                stdout_lines = code_stdout.strip().splitlines()
                max_lines = 30
                if len(stdout_lines) > max_lines:
                    truncated = stdout_lines[:max_lines]
                    truncated.append(f"... (총 {len(stdout_lines)}줄 중 앞 {max_lines}줄만 표시)")
                    code_stdout_display = "\n".join(truncated)
                else:
                    code_stdout_display = "\n".join(stdout_lines)
                sections.append("[코드 로그]\n" + code_stdout_display)

            if engine_summary and engine_summary.strip():
                sections.append("[백테스트 결과]\n" + engine_summary.strip())

            def _format_error(prefix: str, payload: Optional[dict]) -> None:
                if not payload:
                    return
                message = str(payload.get('error') or payload)
                traceback_text = payload.get('traceback')
                if isinstance(traceback_text, str) and traceback_text.strip():
                    traceback_lines = traceback_text.strip().splitlines()
                    snippet = "\n".join(traceback_lines[:10])
                    if len(traceback_lines) > 10:
                        snippet += "\n... (traceback truncated)"
                    message += f"\n{snippet}"
                sections.append(f"[{prefix}]\n{message}")

            _format_error("코드 실행 오류", code_error)
            _format_error("백테스트 오류", engine_error)

            if sections:
                final_text = "\n\n".join(sections)

            success = bool(plan_dict) and not code_error and not engine_error
            if success:
                if engine_summary and engine_summary.strip():
                    print("\n[BacktestEngine]\n" + engine_summary.strip())
                return final_text

            if code_error:
                last_error_info = {
                    'stage': 'code_execution',
                    'error': code_error.get('error') if isinstance(code_error, dict) else str(code_error),
                    'stdout': code_stdout,
                    'traceback': code_error.get('traceback') if isinstance(code_error, dict) else None,
                    'raw_response': result,
                    'summary': summary_lines,
                    'execution_plan': execution_plan,
                }
            elif engine_error:
                last_error_info = {
                    'stage': 'engine_execution',
                    'error': engine_error.get('error') if isinstance(engine_error, dict) else str(engine_error),
                    'traceback': engine_error.get('traceback') if isinstance(engine_error, dict) else None,
                    'raw_response': result,
                    'summary': summary_lines,
                    'execution_plan': execution_plan,
                    'engine_summary': engine_summary,
                }
            else:
                last_error_info = {
                    'stage': 'unknown',
                    'error': '유효한 백테스트 입력을 생성하지 못했습니다.',
                    'raw_response': result,
                    'summary': summary_lines,
                    'execution_plan': execution_plan,
                }

        return final_text
    except Exception as exc:  # pragma: no cover - runtime safety net
        print(
            f"[HeadAgency] Failed to run BacktestAgency branch: {exc}",
            file=sys.stderr,
        )
        return None


def run_interactive(
    agency: HeadAgency,
    *,
    key_file: Path,
    key_env: str,
    temperature: float,
    model: Optional[str],
    user_request: Optional[str],
    max_depth: int,
) -> None:
    print("HeadAgency ready. Type your messages, or press Ctrl+C to exit.")
    try:
        while True:
            user_message = input("You > ").strip()
            if not user_message:
                continue
            response = agency.respond(user_message)
            print(f"HeadAgency > {response}\n")
            handle_branch_result(
                response,
                agency=agency,
                original_message=user_message,
                key_file=key_file,
                key_env=key_env,
                temperature=temperature,
                model=model,
                user_request=user_request,
                max_depth=max_depth,
            )
    except KeyboardInterrupt:
        print("\nGoodbye!")


def main() -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args()
    user_request = load_user_request_text(
        inline=args.user_request,
        file_path=args.user_request_file,
    )
    agency = create_agency(
        prompt_path=args.prompt,
        key_path=args.key_file,
        key_env=args.key_env,
        temperature=args.temperature,
        model=args.model,
        user_request=user_request,
    )

    if args.message:
        response = agency.respond(args.message)
        print(response)
        handle_branch_result(
            response,
            agency=agency,
            original_message=args.message,
            key_file=args.key_file,
            key_env=args.key_env,
            temperature=args.temperature,
            model=args.model,
            user_request=user_request,
            max_depth=args.max_depth,
        )
    else:
        run_interactive(
            agency,
            key_file=args.key_file,
            key_env=args.key_env,
            temperature=args.temperature,
            model=args.model,
            user_request=user_request,
            max_depth=args.max_depth,
        )


if __name__ == "__main__":
    main()
