"""Serve one Fontify run in TensorBoard's native Time Series dashboard."""

import argparse
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import zipfile

from tensorboard import assets, program


# Apply the reference layout before TensorBoard reads its saved preferences.
# Native controls remain interactive throughout the session.
LAYOUT_JS = """
if (!location.hash || location.hash === '#' || location.hash.startsWith('#images')) {
  history.replaceState(null, '', location.pathname + location.search + '#timeseries');
}
window.addEventListener('hashchange', () => {
  if (location.hash.startsWith('#images')) location.replace('#timeseries');
});
if (location.hash.startsWith('#timeseries')) {
  try {
    const key = '_tb_global_settings';
    const saved = JSON.parse(localStorage.getItem(key) || '{}');
    localStorage.setItem(key, JSON.stringify({...saved,
      sideBarWidthInPercent: 20, timeSeriesSettingsPaneOpened: true,
      timeSeriesCardMinWidth: 335, scalarSmoothing: 0.6, tooltipSort: 'nearest',
      stepSelectorEnabled: true, rangeSelectionEnabled: false,
      linkedTimeEnabled: false, ignoreOutliers: true, savingPinsEnabled: true
    }));
  } catch (error) {
    console.warn('TensorBoard layout preferences are unavailable', error);
  }
}
"""

LAYOUT_CSS = """
@media (min-width: 1000px) {
  metrics-main-view-component .split-content > .sidebar {
    flex-basis: max(184px, 12.5vw) !important;
  }
}
@media (min-width: 1640px) {
  /* Keep three columns at the reference setting, including on wide monitors.
     Changing the card width in Settings restores TensorBoard's own grid. */
  metrics-card-grid-component .card-grid[style*="335px"] {
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
  }
}
"""


def dashboard_assets(time_series_only=False):
    """Keep upstream plugins and serve the startup preferences on this port only."""
    package = io.BytesIO()
    with assets.get_default_assets_zip_provider()() as stream:
        with zipfile.ZipFile(stream) as original, zipfile.ZipFile(package, 'w') as output:
            for name in original.namelist():
                data = original.read(name)
                if name == 'index.html':
                    data = data.replace(
                        b'<head>', b'<head><script src="./fontify-layout.js"></script>'
                        b'<link rel="stylesheet" href="./fontify-layout.css">', 1
                    )
                output.writestr(name, data)
            js = LAYOUT_JS.replace("location.hash.startsWith('#images')", "false") if not time_series_only else LAYOUT_JS
            output.writestr('fontify-layout.js', js)
            output.writestr('fontify-layout.css', LAYOUT_CSS)
    contents = package.getvalue()
    return lambda: io.BytesIO(contents)


def has_events(directory):
    return any(directory.glob('events.out.tfevents.*'))


def switch_when_live(directory, view):
    while not has_events(directory):
        time.sleep(5)
    # A fresh event accumulator drops the archive when the live run takes over.
    view.cleanup()
    os.execv(sys.executable, [sys.executable, *sys.argv])


def comparison_runs(primary, entries, stroke_entries):
    """Named original event directories and optional matching RGB experiment roots."""
    runs, roots = {}, {}
    for name, path in entries:
        if not name or name in (".", "..", primary) or Path(name).name != name or name in runs:
            raise ValueError(f"Invalid or repeated comparison run: {name}")
        directory = Path(path).resolve()
        if not has_events(directory):
            raise ValueError(f"No TensorBoard events for {name}: {directory}")
        runs[name] = directory
    for name, path in stroke_entries:
        if name not in runs or name in roots:
            raise ValueError(f"Unknown or repeated RGB comparison run: {name}")
        roots[name] = (Path(path).resolve(), runs[name])
    return runs, roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='SummaryWriter directory of the current experiment')
    parser.add_argument('--run-name', default='RunB_StrokeExtraction')
    parser.add_argument('--compare-run', action='append', nargs=2, default=[],
                        metavar=('NAME', 'LOG_DIR'), help='Additional selectable run; repeat as needed')
    parser.add_argument('--compare-stroke', action='append', nargs=2, default=[],
                        metavar=('NAME', 'ROOT'), help='Per-run RGB preview root for a comparison run')
    parser.add_argument('--preview-dir', type=Path,
                        help='Optional archived run shown until the first live event')
    parser.add_argument('--stroke-preview-root', type=Path, help='RGB experiment root for the four-section validation card')
    parser.add_argument('--preview-font', type=Path, help='Font with Chinese character coverage')
    parser.add_argument('--image-retention', type=int, default=60, help='maximum image steps kept per tag')
    parser.add_argument('--port', type=int, default=6007)
    args = parser.parse_args()
    name, directory = args.run_name, args.run_dir.resolve()
    live_directory = directory
    if not name or name in ('.', '..') or Path(name).name != name:
        parser.error('--run-name must be a single directory name')
    showing_preview = not has_events(directory) and args.preview_dir is not None
    if showing_preview:
        preview = args.preview_dir.resolve()
        if not has_events(preview):
            parser.error(f'Preview contains no event file: {preview}')
        name, directory = preview.name, preview
    try:
        comparisons, rgb_comparisons = comparison_runs(name, args.compare_run, args.compare_stroke)
    except ValueError as err:
        parser.error(str(err))
    print(f'TensorBoard run {name}  {directory}', flush=True)
    view = tempfile.TemporaryDirectory(prefix='fontify-tb-view-')
    try:
        for run_name, log_dir in {name: directory, **comparisons}.items():
            (Path(view.name) / run_name).symlink_to(log_dir, target_is_directory=True)
        if showing_preview:
            threading.Thread(target=switch_when_live, args=(live_directory, view),
                             daemon=True).start()
        server_class = None
        if args.stroke_preview_root and not showing_preview:
            if not args.preview_font or not args.preview_font.is_file():
                parser.error('--stroke-preview-root requires --preview-font')
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from tools.stroke_tb_preview import server_for
            server_class = server_for(args.stroke_preview_root, directory, args.preview_font, name, rgb_comparisons)
        app = program.TensorBoard(assets_zip_provider=dashboard_assets(bool(args.stroke_preview_root)), server_class=server_class)
        app.configure(argv=[
            'tensorboard', '--logdir', view.name, '--load_fast=false',
            '--samples_per_plugin', f'images={args.image_retention},scalars=100000', '--reload_interval', '5',
            '--max_reload_threads', str(min(4, 1 + len(comparisons))),
            '--host', '127.0.0.1', '--port', str(args.port),
        ])
        return app.main()
    finally:
        view.cleanup()


if __name__ == '__main__':
    sys.exit(main())
