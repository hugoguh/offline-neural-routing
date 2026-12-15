# Security

This is a proof of concept maintained in spare time, so there is no support schedule and no promised reply time. Reports are
read, and they will be answered when possible.

## Reporting a vulnerability

Please report it privately, not in a public issue: open the **Security** tab of this repository and choose
**Report a vulnerability**. Describe what you found, how to reproduce it, and the device and browser if it concerns the page.
Please do not include personal information.

If that button is missing, open a public issue that says only "I have a security report", with no details, and a private
channel will be arranged.

If a report is confirmed, it will be fixed on `main` and the demo rebuilt, and you will be credited unless you prefer not.
Please allow a reasonable time for a fix before publishing details.

## What the page does

The page loads its files from the site it is opened on and from nowhere else: no third-party scripts, no analytics, no
cookies. The planning runs on the device and nothing you enter is sent anywhere. It keeps on the device a copy of its own
files (for offline use) and your light or dark theme choice. The host of the page sees the downloads, as with any website.
A saved copy picks up a new version once every open copy has been closed.

## What is in scope

- The demo page and its scripts in `web-demo/` and `js/`, including the service worker that saves the page for offline use.
- The Python code in `scripts/` and `routing/`. `scripts/serve_demo.py` listens on every network interface by default, so
  anyone who can reach the computer can download the page and the model files. Run it on a network you trust, or add
  `--host 127.0.0.1` to keep it to this computer.
- The copy of ONNX Runtime Web in `third_party/ort/`: if it is older than a release that fixes a known vulnerability, an
  ordinary issue is fine.

## What is not in scope

- Weaknesses in ONNX Runtime Web itself or in the original model code
  ([optw_rl](https://github.com/mustelideos/optw_rl)): please report those to their projects.
- The quality of the routes. A poor or wrong route is a bug, not a vulnerability: use the
  [bug form](https://github.com/hugoguh/offline-neural-routing/issues/new/choose).

## Supported versions

Only the latest `main` and the demo built from it.
