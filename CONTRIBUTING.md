# Contributing

This is a proof of concept: a neural routing model for one problem (OPTW) on two benchmark regions, running offline in the
browser. Bug reports, fixes and clearer docs are welcome.

It is maintained in spare time, so a reply can take a while, and a change that widens the scope may be declined even if it
is good.

- **Report a bug** with the [bug form](https://github.com/hugoguh/offline-neural-routing/issues/new/choose). The device and
  browser matter most, because the page runs on the device. For a question or an idea, open a blank issue.
- **Open an issue before a large change,** above all one that widens the scope (another problem, another model, more regions);
  [docs/extending.md](docs/extending.md) says how the project is split and where a new model or problem plugs in. Smaller
  fixes can go straight to a pull request.
- **Keep a pull request small and about one thing,** and add or update a test where the change can be tested.
- **Run the tests before you open one.** The steps are in [Run it](README.md#run-it): you need Node.js and the optw_rl code
  at the pinned commit. `uv run pytest` runs the Python tests and, through Node, the JavaScript ones; a test that cannot run
  is skipped, so read the skip lines at the end. The same command runs on every pull request, so for a change to the docs
  only, the pull request's own run is enough.
- **Say what you did not run.** If a check needs a device you do not have, such as an iPad, say so in the pull request.

By contributing you agree that your contribution is licensed under the [MIT licence](LICENSE) of this repository.
