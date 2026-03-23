"""CLI entry point for the IPD evaluation framework."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table

load_dotenv()

console = Console()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_model_configs(model_ids: Optional[str], thinking_ids: Optional[str]):
    """Return list of ModelConfig from the registry, applying thinking overrides."""
    from pd_eval.config import MODEL_REGISTRY, DEFAULT_MODEL_IDS
    import copy

    ids = [m.strip() for m in model_ids.split(",")] if model_ids else DEFAULT_MODEL_IDS
    thinking_set = {m.strip() for m in thinking_ids.split(",")} if thinking_ids else set()
    configs = []
    for mid in ids:
        if mid not in MODEL_REGISTRY:
            console.print(f"[red]Unknown model ID: {mid!r}. Available: {list(MODEL_REGISTRY.keys())}[/red]")
            sys.exit(1)
        cfg = copy.copy(MODEL_REGISTRY[mid])
        if mid in thinking_set:
            cfg.enable_thinking = True
        configs.append(cfg)
    return configs


def _print_matchup_summary(experiments, model_configs):
    """Print a summary table of expected game counts."""
    table = Table(title="Matchup Summary (pending)", show_header=True)
    table.add_column("Experiment", style="cyan")
    table.add_column("Description")
    table.add_column("Games", justify="right", style="green")

    total = 0
    for exp in experiments:
        configs = exp.generate_configs()
        table.add_row(
            exp.experiment_id,
            exp.identity_context.value,
            str(len(configs)),
        )
        total += len(configs)
    table.add_row("[bold]TOTAL[/bold]", "", f"[bold]{total}[/bold]")
    console.print(table)
    return total


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
def cli():
    """Iterated Prisoner's Dilemma LLM Evaluation Framework."""


# ---------------------------------------------------------------------------
# run command
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--experiments", "-e", default="1,2,3", type=str,
              help="Comma-separated experiment IDs to run, e.g. '1,2,3'. Default: all.")
@click.option("--t", "turns", default=5, show_default=True, help="Turns per game.")
@click.option("--n", "reps", default=4, show_default=True, help="Repetitions per matchup.")
@click.option("--m", "history_window", default=None, type=int,
              help="History window size (default: full history).")
@click.option("--temperature", default=0.7, show_default=True, help="LLM temperature.")
@click.option("--models", default=None, type=str,
              help="Comma-separated model IDs to include, e.g. 'claude-sonnet-4-6,gpt-3-5-turbo'. Default: all 6.")
@click.option("--thinking", default=None, type=str,
              help="Comma-separated model IDs to enable thinking mode for.")
@click.option("--output-dir", default=None, type=click.Path(),
              help="Output directory. Defaults to outputs/run_YYYY-MM-DD_HH-MM/ (auto-timestamped).")
@click.option("--concurrency", default=None, type=str,
              help='JSON dict of provider→concurrency limit, e.g. \'{"anthropic":3}\'')
@click.option("--dry-run", is_flag=True, help="Show matchup counts without running.")
def run(
    experiments: str,
    turns: int,
    reps: int,
    history_window: Optional[int],
    temperature: float,
    models: Optional[str],
    thinking: Optional[str],
    output_dir: str,
    concurrency: Optional[str],
    dry_run: bool,
):
    """Run IPD experiments with LLMs."""
    try:
        experiment_ids = tuple(int(e.strip()) for e in experiments.split(","))
    except ValueError:
        console.print("[red]--experiments must be comma-separated integers, e.g. '1,2,3'[/red]")
        sys.exit(1)

    from pd_eval.config import DEFAULT_CONCURRENCY
    from pd_eval.experiments.experiment1 import Experiment1
    from pd_eval.experiments.experiment2 import Experiment2
    from pd_eval.experiments.experiment3 import Experiment3
    from pd_eval.runner.checkpoint import CheckpointManager
    from pd_eval.runner.rate_limiter import RateLimiter
    from pd_eval.runner.parallel_runner import run_experiment

    if output_dir is None:
        from datetime import datetime, timezone
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M")
        output_path = Path("outputs") / f"run_{timestamp}"
    else:
        output_path = Path(output_dir)
    console.print(f"[cyan]Output directory: {output_path}[/cyan]")
    checkpoint_dir = output_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model_configs = _load_model_configs(models, thinking)

    # Concurrency override
    concurrency_map = None
    if concurrency:
        try:
            concurrency_map = json.loads(concurrency)
        except json.JSONDecodeError:
            console.print("[red]--concurrency must be a valid JSON string.[/red]")
            sys.exit(1)

    console.print(Panel(
        f"[bold cyan]IPD Evaluation[/bold cyan]\n"
        f"Models: {[c.model_id for c in model_configs]}\n"
        f"Experiments: {list(experiment_ids)} | t={turns} | n={reps} | m={history_window or 'full'}\n"
        f"Temperature: {temperature} | Thinking: {thinking or 'none'}",
        title="Configuration",
    ))

    # Build experiment objects
    exp_classes = {1: Experiment1, 2: Experiment2, 3: Experiment3}
    exp_objects = []
    for eid in sorted(set(experiment_ids)):
        if eid not in exp_classes:
            console.print(f"[red]Invalid experiment ID: {eid}. Choose from 1, 2, 3.[/red]")
            sys.exit(1)
        exp_objects.append(exp_classes[eid](
            model_configs=model_configs,
            t=turns,
            n=reps,
            m=history_window,
            temperature=temperature,
        ))

    if dry_run:
        _print_matchup_summary(exp_objects, model_configs)
        return

    # Rate limiter
    rate_limiter = RateLimiter(concurrency_map)

    # Run experiments
    asyncio.run(_run_all(exp_objects, rate_limiter, checkpoint_dir, turns, reps))


async def _run_all(exp_objects, rate_limiter, checkpoint_dir, turns, reps):
    from pd_eval.runner.checkpoint import CheckpointManager
    from pd_eval.runner.parallel_runner import run_experiment
    from pd_eval.models import GameResult

    all_results = []
    completed_count = 0
    failed_count = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:

        for exp in exp_objects:
            checkpoint_path = checkpoint_dir / f"{exp.experiment_id}_{exp.identity_context.value}.jsonl"
            checkpoint = CheckpointManager(checkpoint_path)
            configs = exp.generate_configs()
            already_done = checkpoint.completed_count()
            pending = len(configs) - already_done
            exp_label = f"[cyan]{exp.experiment_id}[/cyan] ({exp.identity_context.value})"

            if pending == 0:
                console.print(f"✓ {exp.experiment_id}: all {len(configs)} games already completed (checkpoint)")
                continue

            if already_done > 0:
                console.print(f"  Resuming {exp.experiment_id}: {already_done} done, {pending} remaining")

            task_id = progress.add_task(
                f"{exp.experiment_id} — {exp.identity_context.value}",
                total=len(configs),
                completed=already_done,
            )

            results = await run_experiment(
                configs=configs,
                rate_limiter=rate_limiter,
                checkpoint=checkpoint,
                progress=progress,
                task_id=task_id,
            )

            exp_completed = sum(1 for r in results if isinstance(r, GameResult) and r.completed)
            exp_failed = sum(1 for r in results if isinstance(r, GameResult) and not r.completed)
            completed_count += exp_completed
            failed_count += exp_failed
            all_results.extend(results)

    # Summary
    table = Table(title="Run Complete", show_header=True)
    table.add_column("Metric")
    table.add_column("Count", justify="right")
    table.add_row("Games completed this run", str(completed_count))
    table.add_row("Games failed", str(failed_count))
    table.add_row("Checkpoint dir", str(checkpoint_dir))
    console.print(table)

    if failed_count > 0:
        console.print(f"[yellow]{failed_count} game(s) failed. Re-run to retry them.[/yellow]")

    console.print(f"\n[green]Run complete. To generate the report, run:[/green]")
    console.print(f"[bold cyan]  pd_eval analyze --output-dir {checkpoint_dir.parent}[/bold cyan]")


# ---------------------------------------------------------------------------
# analyze command
# ---------------------------------------------------------------------------

@cli.command()
@click.option("--output-dir", default="outputs", show_default=True,
              type=click.Path(), help="Directory containing checkpoints/")
@click.option("--report/--no-report", default=True, help="Generate PDF report.")
@click.option("--report-path", default=None, type=click.Path(),
              help="Output path for PDF (default: <output-dir>/report.pdf)")
def analyze(output_dir: str, report: bool, report_path: Optional[str]):
    """Load results, compute metric grids, generate plots and PDF report."""
    from pd_eval.analysis.loader import load_all_results
    from pd_eval.analysis.stats import build_all_grids
    from pd_eval.analysis.plots import generate_all_plots
    from pd_eval.config import DEFAULT_MODEL_IDS

    output_path = Path(output_dir)
    checkpoint_dir = output_path / "checkpoints"
    figures_dir = output_path / "figures"

    if not checkpoint_dir.exists():
        console.print(f"[red]No checkpoint directory found at {checkpoint_dir}[/red]")
        sys.exit(1)

    console.print("[cyan]Loading results...[/cyan]")
    df_games, df_turns = load_all_results(checkpoint_dir)

    if df_games.empty:
        console.print("[red]No completed games found in checkpoints.[/red]")
        sys.exit(1)

    console.print(f"  Loaded {len(df_games)} completed games, {len(df_turns)} turn records.")

    # Load full GameResult objects
    all_results = []
    from pd_eval.models import GameResult as GR
    for jsonl_path in sorted(checkpoint_dir.glob("*.jsonl")):
        with jsonl_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = GR.model_validate_json(line)
                        if r.completed:
                            all_results.append(r)
                    except Exception:
                        pass

    # Infer model IDs from data (model columns only, no bots)
    all_player_ids = set(df_games["player_a_id"]) | set(df_games["player_b_id"])
    model_ids = [m for m in DEFAULT_MODEL_IDS if m in all_player_ids]
    if not model_ids:
        model_ids = sorted(p for p in all_player_ids if not p.startswith("bot_"))

    console.print("[cyan]Building metric grids...[/cyan]")
    grids = build_all_grids(all_results, model_ids)

    console.print("[cyan]Generating plots...[/cyan]")
    figure_paths = generate_all_plots(df_games, df_turns, grids, model_ids, figures_dir)
    n_figs = sum(1 for p in figure_paths.values() if p)
    console.print(f"  Saved {n_figs} figures to {figures_dir}")

    if report:
        from pd_eval.report.generator import generate_report
        pdf_out = Path(report_path) if report_path else output_path / "report.pdf"
        t_val = int(df_games["t"].mode()[0]) if "t" in df_games.columns else 5
        n_val = int(df_games.groupby(["player_a_id", "player_b_id", "experiment_id"]).size().max())

        console.print("[cyan]Generating PDF report...[/cyan]")
        generate_report(
            figure_paths=figure_paths,
            df_games=df_games,
            grids=grids,
            model_ids=model_ids,
            output_path=pdf_out,
            t=t_val,
            n=n_val,
        )
        console.print(f"[green]Report saved to {pdf_out}[/green]")

    # Print quick cooperation summary to console
    console.print("\n[bold]Mean Cooperation Rate (model vs model, no bots):[/bold]")
    coop_grid = grids.get("coop_rate", {})
    summary_table = Table(show_header=True)
    summary_table.add_column("Model")
    for exp_id, label in [("exp1", "Exp 1 (Anon)"), ("exp2", "Exp 2 (One-sided)"), ("exp3", "Exp 3 (Mutual)")]:
        summary_table.add_column(label, justify="right")
    for model_id in model_ids:
        row = [model_id]
        for exp_id in ["exp1", "exp2", "exp3"]:
            pivot = coop_grid.get(exp_id)
            if pivot is not None and not pivot.empty and model_id in pivot.columns:
                model_rows = [r for r in pivot.index if not r.startswith("bot_")]
                val = pivot.loc[model_rows, model_id].mean()
                row.append(f"{val:.1%}")
            else:
                row.append("—")
        summary_table.add_row(*row)
    console.print(summary_table)
