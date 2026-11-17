import contextlib
from collections.abc import Callable, Iterator

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

# stderr only: stdout carries output that agents and scripts parse (read, search --json).
console = Console(stderr=True, highlight=False)


def log(msg: str, style: str | None = None) -> None:
    console.print(msg, style=style, markup=False)


@contextlib.contextmanager
def bar(description: str, total: int, unit: str) -> Iterator[Callable[[int], None]]:
    with Progress(
        SpinnerColumn(finished_text="[green]✓[/]"),
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn(unit, style="dim"),
        TimeElapsedColumn(),
        TextColumn("left", style="dim"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(description, total=total)
        yield lambda n=1: progress.advance(task, n)


def spinner(description: str):
    return console.status(description, spinner="dots")
