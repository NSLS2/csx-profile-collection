# Update the beamline guide

You can edit a page on GitHub without cloning the repository, or work in a
local checkout. Both routes change the same [Markdown files](https://github.com/NSLS2/csx-profile-collection/tree/main/docs).

## Edit one page on GitHub

1. On the **page you want to change**, select **Edit on GitHub** to open its
   Markdown source on GitHub. Sign in if prompted.
1. Make the edit and select **Preview** to check the wording. *The preview may
   look slightly wrong, since the documentation builder uses a different
   renderer than GitHub's website does. You can edit and preview locally (see below).*
1. Select **Commit changes…**. With write access, you can commit directly to
   `main`. If you prefer review or don't have write access, choose a new branch
   (in your fork if prompted) and open a pull request against `main`.

If you know what's missing but not the answer, [open an issue](https://github.com/NSLS2/csx-profile-collection/issues)
with the page link and the question.

## Edit and preview locally

Use your existing checkout, or clone the repository:

```bash
git clone https://github.com/NSLS2/csx-profile-collection.git
cd csx-profile-collection
```

Start on `main`. If you plan to open a pull request, create a branch first
with `git switch -c docs/guide-update`.

Edit the `.md` file under `docs/`. Run `pixi run docs-live` for a live preview,
then `pixi run docs` to build with warnings treated as errors. Open
`docs/_build/html/index.html` and follow the link to your page.

With write access, you can commit and push directly to `main`. For a pull
request, commit on your branch, push it to the repository or your fork, and
open the request against `NSLS2/csx-profile-collection:main`.

## Choose the page

Update an existing page if it fits. For a new page, choose its purpose:
**tutorial** to practice, **how-to** to finish a task, **explanation** to understand
why, or **reference** to look something up. Add it to that category's `toctree` in
`docs/tutorial.md`, `docs/how-to.md`, `docs/explanation.md` or `docs/reference.md`.

Packaged profiles go in `docs/profiles/<name>.md` with underscores replaced
by hyphens; the profile index picks them up automatically. Use `literalinclude`
with source markers as in the [collection walkthrough](../profiles/collection.md).
For the generated Python API, edit the source docstring, not `docs/api/`.

## Review it as a reader

Name the applicable station or profile and use simulated data for practice.
Keep proposal details, credentials and internal logs out of public issues and
pull requests. The **Docs** workflow builds pull requests for review. A push to
`main`, whether a direct commit or a merged pull request, publishes the guide
after a successful build. It does not deploy beamline software.

[Diátaxis](https://diataxis.fr/) · [MyST Markdown](https://myst-parser.readthedocs.io/) ·
[Docs workflow](https://github.com/NSLS2/csx-profile-collection/blob/main/.github/workflows/docs.yml)
