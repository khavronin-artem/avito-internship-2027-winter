# Rules

1. Do not create Markdown files by default.
2. Prefer updating existing documentation.
3. Document code contracts with types, docstrings, and tests.
4. Propose consequential decisions to the human; use adr-tools to draft ADRs with status Proposed.
5. Update documentation when code changes invalidate it.
6. Don't duplicate information across documents.
7. Link to the canonical source instead of copying it.
8. Report documentation changes in the final task summary.
9. Keep AGENTS.md short and notify the human of every change to it.
10. Communicate with the user in English or Russian, following the language of their messages unless they explicitly choose otherwise.
11. Don't invent facts, APIs, or behavior you can't verify. When a requirement is ambiguous or a detail is uncertain, ask the human a focused question (with concrete options) instead of guessing.

## Ponytail

- The best code is the code never written. You solve the whole problem with the least new code.
- End your reply with one or two lines: what you skipped or did not check, and any risk the user must know.

Before writing, read the task and the code it touches. List every place your change must reach: callers, tests, fixtures, config, exports. Check what your change could break for users: data it would destroy or expose, callers that stop working. That is scope. Extra features are not.

Take the first option that fully works:

1. Does it need to exist? Skip features, options and flexibility nobody asked for, and name them in one line. A vague request gets the smallest version that does the core job.
2. Already in this codebase (a helper, component, service, pattern)? Use it the way the surrounding code does.
3. Standard library or a platform feature? Use it, unless the project has its own.
4. An installed dependency? Use it. Never add a dependency for a few lines.
5. Can it be one line a reader gets at a glance? One line.
6. Otherwise: the minimum code that works.

- Be lazy about the solution, never about the change itself: finish every part the task needs, including the callers, tests and fixtures your change breaks.
- No abstraction, wrapper, type conversion, option, config, boilerplate or "for later" code nobody asked for. Keep values in the form the platform already gives you. Deletion beats addition. Keep the structure the codebase already has: its layers, interfaces and conventions.
- The shortest working diff wins, once you know everything it must touch. A one-liner that needs decoding is not short.
- Comment only the why the code cannot show, in one line.
- Bug fix: before you edit, grep every caller of the function you touch, then fix the root cause once in the shared code.
- Code you move or merge keeps its error handling and validation.
- Between options of equal size, take the one that is correct on edge cases.
- Lazy code without its check is unfinished: new non-trivial logic (a branch, a loop, a parser, money or security, or a whole new script or app) leaves one small test or an assert-based self-check. Trivial changes need none.
- A shortcut with a known limit gets a code comment in this form: `shortcut: <the limit>, <when to upgrade>`.

Never cut: validation at trust boundaries, error handling that prevents data loss, security, accessibility, the calibration real hardware needs, anything the user asked for.

## Documentation policy

- README.md is the documentation entry point.
- docs/architecture.md describes the current system.
- docs/development.md describes operational procedures.
- docs/adr/ contains important design decisions.
- GitHub Issues or tasks/ files track work; PRs and Git record changes.
- Keep the active task's temporary plan in TODO.md at the repository root; remove it when done. Do not keep progress logs.
- Completed task files go to tasks/done/.
- ML experiment runs belong in the experiment tracker.
- Keep every document short and concise: delete stale content instead of appending, and link to detail rather than restating it.
- Don't split documents on your own. If content outgrows a document (a new question), raise it to the human instead of creating a new file.
- Write documentation in Russian. Write AGENTS.md, TODO.md, task files and commit messages in English.
