from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _series(records: list[dict[str, Any]], key: str) -> list[float]:
    return [float(record.get(key, 0.0)) for record in records]


def _moving_average(values: list[float], window: int) -> list[float]:
    if not values:
        return []
    size = max(1, min(window, len(values)))
    averaged: list[float] = []
    running = 0.0
    for index, value in enumerate(values):
        running += float(value)
        if index >= size:
            running -= float(values[index - size])
        averaged.append(running / min(index + 1, size))
    return averaged


def _svg_line_chart(title: str, steps: list[int], series: list[tuple[str, list[float], str]]) -> str:
    width = 560
    height = 280
    left = 52
    right = 18
    top = 22
    bottom = 36
    plot_w = width - left - right
    plot_h = height - top - bottom
    valid_values = [value for _, values, _ in series for value in values]
    if not valid_values:
        valid_values = [0.0]
    min_y = min(valid_values)
    max_y = max(valid_values)
    if min_y == max_y:
        min_y -= 1.0
        max_y += 1.0
    min_x = min(steps) if steps else 0
    max_x = max(steps) if steps else 1
    if min_x == max_x:
        max_x += 1

    def x_pos(step: int) -> float:
        return left + (step - min_x) / (max_x - min_x) * plot_w

    def y_pos(value: float) -> float:
        return top + (1.0 - (value - min_y) / (max_y - min_y)) * plot_h

    grid = []
    labels = []
    for tick in range(5):
        y = top + tick / 4 * plot_h
        value = max_y - tick / 4 * (max_y - min_y)
        grid.append(f"<line x1='{left}' y1='{y:.1f}' x2='{width-right}' y2='{y:.1f}' stroke='#d7dde8' stroke-width='1' />")
        labels.append(f"<text x='8' y='{y + 4:.1f}' font-size='11' fill='#445'>{value:.3f}</text>")

    lines = []
    legend = []
    for index, (name, values, color) in enumerate(series):
        points = ' '.join(f"{x_pos(step):.1f},{y_pos(value):.1f}" for step, value in zip(steps, values))
        if points:
            lines.append(f"<polyline fill='none' stroke='{color}' stroke-width='2.2' points='{points}' />")
        legend_y = 18 + index * 18
        legend.append(f"<rect x='{width - 170}' y='{legend_y - 9}' width='10' height='10' fill='{color}' rx='2' />")
        legend.append(f"<text x='{width - 154}' y='{legend_y}' font-size='12' fill='#223'>{name}</text>")

    return f"""
    <div class='chart-card'>
      <div class='chart-title'>{title}</div>
      <svg viewBox='0 0 {width} {height}' class='chart-svg' xmlns='http://www.w3.org/2000/svg'>
        <rect x='0' y='0' width='{width}' height='{height}' fill='white' rx='12' />
        <line x1='{left}' y1='{top}' x2='{left}' y2='{height-bottom}' stroke='#223' stroke-width='1.2' />
        <line x1='{left}' y1='{height-bottom}' x2='{width-right}' y2='{height-bottom}' stroke='#223' stroke-width='1.2' />
        {''.join(grid)}
        {''.join(labels)}
        {''.join(lines)}
        {''.join(legend)}
        <text x='{left}' y='{height-8}' font-size='11' fill='#445'>step {min_x} -> {max_x}</text>
      </svg>
    </div>
    """


def _render_html_dashboard(
    metrics: list[dict[str, Any]],
    plots_dir: Path,
    moving_window: int,
    steps: list[int],
    loss_total: list[float],
    loss_td: list[float],
    loss_bc: list[float],
    loss_margin: list[float],
    td_error: list[float],
    priority_mean: list[float],
    buffer_size: list[float],
    demo_size: list[float],
) -> str:
    html = f"""<!DOCTYPE html>
<html lang='en'>
<head>
  <meta charset='utf-8' />
  <title>Training Dashboard</title>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; margin: 24px; background: #f4f7fb; color: #1f2a37; }}
    h1 {{ margin-bottom: 4px; }}
    p {{ color: #516072; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(360px, 1fr)); gap: 18px; margin-top: 20px; }}
    .chart-card {{ background: white; border-radius: 14px; padding: 14px; box-shadow: 0 10px 30px rgba(20, 40, 80, 0.08); }}
    .chart-title {{ font-weight: 600; margin-bottom: 8px; }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .summary {{ display: grid; grid-template-columns: repeat(4, minmax(140px, 1fr)); gap: 12px; margin-top: 18px; }}
    .metric {{ background: white; border-radius: 12px; padding: 12px 14px; box-shadow: 0 8px 24px rgba(20, 40, 80, 0.06); }}
    .metric .label {{ font-size: 12px; color: #66758a; }}
    .metric .value {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
    code {{ background: #eef3fb; padding: 2px 6px; border-radius: 6px; }}
  </style>
</head>
<body>
  <h1>Training Dashboard</h1>
  <p>records: <code>{len(metrics)}</code> | moving window: <code>{max(1, min(moving_window, len(metrics)))}</code></p>
  <div class='summary'>
    <div class='metric'><div class='label'>final loss_total</div><div class='value'>{loss_total[-1]:.4f}</div></div>
    <div class='metric'><div class='label'>final loss_td</div><div class='value'>{loss_td[-1]:.4f}</div></div>
    <div class='metric'><div class='label'>final loss_bc</div><div class='value'>{loss_bc[-1]:.4f}</div></div>
    <div class='metric'><div class='label'>final loss_margin</div><div class='value'>{loss_margin[-1]:.4f}</div></div>
  </div>
  <div class='grid'>
    {_svg_line_chart('Training Losses', steps, [('loss_total', loss_total, '#0f766e'), ('loss_td', loss_td, '#2563eb'), ('loss_bc', loss_bc, '#dc2626'), ('loss_margin', loss_margin, '#7c3aed')])}
    {_svg_line_chart('Smoothed Losses', steps, [('loss_total_ma', _moving_average(loss_total, moving_window), '#0f766e'), ('loss_td_ma', _moving_average(loss_td, moving_window), '#2563eb'), ('loss_bc_ma', _moving_average(loss_bc, moving_window), '#dc2626'), ('loss_margin_ma', _moving_average(loss_margin, moving_window), '#7c3aed')])}
    {_svg_line_chart('DQfD Signals', steps, [('td_error_mean', td_error, '#ea580c'), ('priority_mean', priority_mean, '#0891b2')])}
    {_svg_line_chart('Replay Buffer', steps, [('buffer_size', buffer_size, '#1d4ed8'), ('demo_size', demo_size, '#16a34a')])}
  </div>
</body>
</html>
"""
    path = plots_dir / 'training_dashboard.html'
    path.write_text(html, encoding='utf-8')
    return str(path)


def render_training_artifacts(
    metrics: list[dict[str, Any]],
    output_dir: str | Path,
    moving_window: int = 5,
    logger: Any | None = None,
) -> list[str]:
    if not metrics:
        return []

    plots_dir = Path(output_dir) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    steps = [int(record.get('global_step', index)) for index, record in enumerate(metrics)]
    loss_total = _series(metrics, 'loss_total')
    loss_td = _series(metrics, 'loss_td')
    loss_bc = _series(metrics, 'loss_bc')
    loss_margin = _series(metrics, 'loss_margin')
    td_error = _series(metrics, 'td_error_mean')
    priority_mean = _series(metrics, 'priority_mean')
    buffer_size = _series(metrics, 'buffer_size')
    demo_size = _series(metrics, 'demo_size')

    generated: list[str] = []
    summary = {
        'steps': len(metrics),
        'final_loss_total': loss_total[-1],
        'final_loss_td': loss_td[-1],
        'final_loss_bc': loss_bc[-1],
        'final_loss_margin': loss_margin[-1],
        'min_loss_total': min(loss_total),
        'max_buffer_size': max(buffer_size),
    }
    summary_path = plots_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    generated.append(str(summary_path))
    generated.append(_render_html_dashboard(metrics, plots_dir, moving_window, steps, loss_total, loss_td, loss_bc, loss_margin, td_error, priority_mean, buffer_size, demo_size))

    try:
        import matplotlib

        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        if logger is not None:
            logger.warning('training plots skipped: %s', exc)
        if logger is not None:
            logger.info('saved HTML training dashboard under %s', plots_dir)
        return generated

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(steps, loss_total, label='loss_total', linewidth=2.0)
    ax.plot(steps, loss_td, label='loss_td', linewidth=1.5)
    ax.plot(steps, loss_bc, label='loss_bc', linewidth=1.5)
    ax.plot(steps, loss_margin, label='loss_margin', linewidth=1.5)
    ax.set_title('Training Losses')
    ax.set_xlabel('global_step')
    ax.set_ylabel('loss')
    ax.grid(alpha=0.25)
    ax.legend()
    path = plots_dir / 'losses.png'
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(str(path))

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(steps, _moving_average(loss_total, moving_window), label='loss_total_ma', linewidth=2.0)
    ax.plot(steps, _moving_average(loss_td, moving_window), label='loss_td_ma', linewidth=1.5)
    ax.plot(steps, _moving_average(loss_bc, moving_window), label='loss_bc_ma', linewidth=1.5)
    ax.plot(steps, _moving_average(loss_margin, moving_window), label='loss_margin_ma', linewidth=1.5)
    ax.set_title(f'Smoothed Losses (window={max(1, min(moving_window, len(metrics)))})')
    ax.set_xlabel('global_step')
    ax.set_ylabel('loss')
    ax.grid(alpha=0.25)
    ax.legend()
    path = plots_dir / 'losses_smoothed.png'
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(str(path))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax1.plot(steps, td_error, label='td_error_mean', linewidth=2.0)
    ax1.plot(steps, priority_mean, label='priority_mean', linewidth=1.8)
    ax1.set_title('TD Signals')
    ax1.set_ylabel('value')
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax2.plot(steps, buffer_size, label='buffer_size', linewidth=2.0)
    ax2.plot(steps, demo_size, label='demo_size', linewidth=1.8)
    ax2.set_title('Replay Buffer Size')
    ax2.set_xlabel('global_step')
    ax2.set_ylabel('count')
    ax2.grid(alpha=0.25)
    ax2.legend()
    path = plots_dir / 'training_signals.png'
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(str(path))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(steps, loss_total, label='loss_total', linewidth=2.0)
    axes[0, 0].plot(steps, loss_bc, label='loss_bc', linewidth=1.5)
    axes[0, 0].set_title('Primary Losses')
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend()

    axes[0, 1].plot(steps, _moving_average(loss_total, moving_window), label='loss_total_ma', linewidth=2.0)
    axes[0, 1].plot(steps, _moving_average(loss_td, moving_window), label='loss_td_ma', linewidth=1.5)
    axes[0, 1].plot(steps, _moving_average(loss_margin, moving_window), label='loss_margin_ma', linewidth=1.5)
    axes[0, 1].set_title('Smoothed Losses')
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend()

    axes[1, 0].plot(steps, td_error, label='td_error_mean', linewidth=2.0)
    axes[1, 0].plot(steps, priority_mean, label='priority_mean', linewidth=1.8)
    axes[1, 0].set_title('DQfD Signals')
    axes[1, 0].set_xlabel('global_step')
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].plot(steps, buffer_size, label='buffer_size', linewidth=2.0)
    axes[1, 1].plot(steps, demo_size, label='demo_size', linewidth=1.8)
    axes[1, 1].set_title('Replay Growth')
    axes[1, 1].set_xlabel('global_step')
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.set_ylabel('value')
    path = plots_dir / 'training_dashboard.png'
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    generated.append(str(path))

    if logger is not None:
        logger.info('saved training visualization artifacts under %s', plots_dir)
    return generated
