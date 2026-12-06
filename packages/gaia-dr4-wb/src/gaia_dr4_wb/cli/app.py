"""Root `wb` CLI application mounting `catalog`, `fit`/`ablate`/`mocks`, and QA (`describe`, `schema`, `issues`, `verify`, `profile`, `synthesize`)."""

from __future__ import annotations

import typer

from ..contracts import emit_cli_envelope
from .cmd_catalog import catalog_app
from .cmd_fit import register_fit_commands
from .cmd_qa import register_qa_commands

app = typer.Typer(
    name="wb",
    help="Gaia DR4 wide-binary gravity & orbital population inference CLI.",
    no_args_is_help=True,
)

emit_envelope = emit_cli_envelope

app.add_typer(catalog_app, name="catalog", help="Catalog build, slice, validate, and bundle utilities.")
register_fit_commands(app, emit_cli_envelope)
register_qa_commands(app, emit_cli_envelope)


def main() -> None:
    app()
