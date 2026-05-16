# AGENTS.md

Repository-level instructions for Codex and other AI coding assistants working in this codebase.

## Core engineering principles

- Prefer simple, maintainable, readable solutions over clever or overly abstract designs.
- Avoid unnecessary indirection, generic frameworks, metaprogramming, dynamic imports, or complex helper layers unless they clearly improve correctness, robustness, or long-term maintainability.
- Robustness and result accuracy matter. Extra complexity is acceptable only when it provides a clear benefit for reliability, validation, correctness, observability, or accuracy.
- Keep changes focused on the requested task. Do not rewrite unrelated modules or introduce broad architectural changes unless explicitly requested.
- Prefer explicit, boring, predictable Python code.
- Preserve existing public APIs and behavior unless the task explicitly asks to change them.

## Python style and typing

- Use modern Python type hints directly, for example `list[str]`, `dict[str, int]`, and `str | None`.
- Do not add `from __future__ import annotations` unless there is a concrete runtime need and the reason is documented in the change summary.
- Prefer clear names and straightforward control flow.
- Include Google-style docstrings for every new function and method you create.
- Avoid unnecessary abstractions such as single-use protocols, factories, base classes, decorators, or context managers.
- Avoid large functions when splitting them improves readability, but do not fragment code into many tiny helpers without a clear purpose.
- Do not silently swallow exceptions. Handle specific exceptions only when there is a meaningful recovery path.
- Use `__name` for methods and attributes intended to be private to the defining class and not part of a child-class inheritance contract.
- Use `_name` for methods and attributes that are non-public but intentionally available for child classes to inherit or override.

## Data models and validation

- Prefer Pydantic models over dataclasses.
- Do not introduce `dataclass` or `@dataclass` unless explicitly requested.
- Request/response schemas, DTOs, validation models, configuration models, and structured domain inputs should be implemented as Pydantic `BaseModel` classes.
- Prefer Pydantic validation over ad-hoc manual validation when modeling structured input/output.
- Keep Pydantic models in dedicated model/schema modules.
- Do not define dataclasses or Pydantic models inline inside endpoint, service, repository, client, or utility modules unless the model is truly private, tiny, and cannot reasonably be reused.
- If a model is shared by more than one function/module, move it to the appropriate schema/model module.
- For Pydantic models, define every field with its own explicit `Field(...)` declaration, including an appropriate `title` and `description`.
- Keep model field names, aliases, defaults, constraints, and descriptions consistent with the existing API style.

## Imports and dependencies

- Use normal, explicit imports for required dependencies.
- Project commands should run from the repository root through `uv run python scripts/<script>.py ...` unless a narrower check is clearly sufficient.
- Do not rely on hidden local environment files for core reproducibility; required inputs should be passed through CLI options, documented paths, or generated artifacts.
- Do not add import-probing blocks such as:

  ```python
  try:
      import package
  except ImportError:
      ...
  ```

  unless the dependency is genuinely optional and the fallback behavior is part of the product design.

- Missing required dependencies should fail clearly and should be fixed in the project dependency configuration.
- Do not add optional dependency fallbacks merely to make local imports pass.
- Do not introduce new third-party dependencies unless they provide a clear benefit and there is no reasonable standard-library or existing-project alternative.
- Keep imports sorted and formatted by Ruff.

## Module organization

- Keep endpoint/router modules thin.
- Put business logic in service modules, validation/data shapes in schema/model modules, and external-system interaction in client/repository modules.
- Do not create dataclasses inside service, endpoint, client, repository, or utility modules.
- Avoid mixing unrelated responsibilities in the same module.
- Keep reusable constants, schemas, and helpers in appropriate dedicated modules.
- When adding a new module, follow the existing package layout and naming conventions.

## Error handling and robustness

- Prefer explicit validation and clear error messages.
- Handle expected failure modes close to where they occur.
- Avoid broad `except Exception` blocks unless they are at an intentional boundary and include logging or conversion to a clear domain/API error.
- Do not hide failures that should be visible during development, testing, or operations.
- When robustness materially improves correctness or result accuracy, it is acceptable to add additional validation, retries, timeout handling, or structured error reporting.
- Keep robustness mechanisms simple and observable.

## API and service design

- Keep API contracts stable unless a breaking change is explicitly requested.
- Use Pydantic models for request and response bodies.
- Keep route handlers focused on request parsing, dependency usage, service calls, and response construction.
- Avoid embedding complex business logic directly in endpoints.
- Prefer dependency injection patterns already used in the project.
- Do not introduce new global mutable state unless it follows the existing application lifecycle pattern.

## Testing and verification

Before completing a change, run the relevant checks for the touched files when available.

- Do not create new tests with `pytest` or `unittest`, and do not include test-writing in implementation plans unless the task explicitly asks for tests.

Required default checks:

```bash
ruff check .
ruff format .
```

If the repository has tests and the change affects behavior, also run the relevant test command, for example:

```bash
pytest
```

If a narrower test target is more appropriate, run the focused test first, for example:

```bash
pytest path/to/test_file.py
```

If checks cannot be run, clearly state which checks were skipped and why.

## Ruff usage

- Use Ruff for linting and formatting.
- Prefer fixing Ruff findings directly instead of suppressing them.
- Do not add `# noqa` comments unless there is a concrete reason and the suppression is narrow.
- Run formatting after code edits:

```bash
ruff format .
```

- Run linting after formatting:

```bash
ruff check .
```

- If safe, use Ruff auto-fixes:

```bash
ruff check . --fix
```

Then review the diff before finishing.

## Change discipline

- Review the final diff before completing the task.
- Remove accidental dataclasses, unnecessary future imports, inline models, defensive optional-import fallbacks, and unused abstractions.
- Keep comments useful and sparse. Explain non-obvious decisions, not obvious code.
- Do not update README, OpenAPI docs, dependency files, or CI configuration unless the requested change requires it.
- Do not perform large refactors while fixing small bugs unless the refactor is necessary for correctness.

## Summary expectations

When finishing a task, summarize:

- What changed.
- Which files were touched.
- Which checks were run, especially `ruff check .` and `ruff format .`.
- Any checks that could not be run.
- Any important tradeoffs or follow-up work.
