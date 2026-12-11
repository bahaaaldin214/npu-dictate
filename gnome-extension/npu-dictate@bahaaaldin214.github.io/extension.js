// Places the NPU Dictate widget. A Wayland application cannot choose its own
// position or stay above other windows, so the shell does it for this one window.
import GLib from 'gi://GLib';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

const APP_ID = 'io.github.bahaaaldin214.NpuDictate';
// Gap between the window and the bottom of the work area. The widget draws its
// own few pixels of margin inside the window, so this stays at zero.
const BOTTOM_GAP = 0;
// The shell positions a new window itself shortly after it appears, so placing
// once is not enough: re-apply after these delays and whenever it moves.
const RETRY_MS = [0, 60, 200, 600];

export default class NpuDictatePlacement extends Extension {
    enable() {
        this._watched = new Map();   // window -> signal ids
        this._sources = new Set();   // pending GLib sources
        this._createdId = global.display.connect('window-created', (_display, win) => this._watch(win));
        for (const actor of global.get_window_actors())
            this._watch(actor.meta_window);
    }

    disable() {
        global.display.disconnect(this._createdId);
        this._createdId = null;
        for (const id of this._sources)
            GLib.source_remove(id);
        this._sources = null;
        for (const win of [...this._watched.keys()])
            this._unwatch(win);
        this._watched = null;
    }

    _watch(win) {
        if (!win || this._watched.has(win))
            return;
        const check = () => this._check(win);
        this._watched.set(win, [
            win.connect('notify::wm-class', check),
            win.connect('notify::gtk-application-id', check),
            win.connect('shown', check),
            win.connect('size-changed', check),
            win.connect('position-changed', check),
            win.connect('unmanaged', () => this._unwatch(win)),
        ]);
        check();
    }

    _unwatch(win) {
        for (const id of this._watched?.get(win) ?? [])
            win.disconnect(id);
        this._watched?.delete(win);
    }

    _check(win) {
        const ids = [win.get_gtk_application_id(), win.get_wm_class()];
        if (!ids.includes(APP_ID)) {
            // Some other application's window: stop listening once it has identified itself.
            if (ids.some(id => id))
                this._unwatch(win);
            return;
        }
        for (const delay of RETRY_MS) {
            const id = GLib.timeout_add(GLib.PRIORITY_DEFAULT, delay, () => {
                this._sources.delete(id);
                if (this._watched?.has(win))
                    this._place(win);
                return GLib.SOURCE_REMOVE;
            });
            this._sources.add(id);
        }
    }

    _place(win) {
        const frame = win.get_frame_rect();
        if (frame.width <= 1 || frame.height <= 1)
            return;
        if (!win.is_above())
            win.make_above();
        if (!win.is_on_all_workspaces())
            win.stick();
        // The screen the window is on; the shell opens it on the screen in use.
        const area = Main.layoutManager.getWorkAreaForMonitor(win.get_monitor());
        const x = area.x + Math.round((area.width - frame.width) / 2);
        const y = area.y + area.height - frame.height - BOTTOM_GAP;
        if (frame.x !== x || frame.y !== y)
            win.move_frame(false, x, y);
        if (GLib.getenv('NPU_DICTATE_EXT_DEBUG')) {
            const now = win.get_frame_rect();
            console.log(`[npu-dictate] frame ${now.x},${now.y} ${now.width}x${now.height} wanted ${x},${y} ` +
                `area ${area.x},${area.y} ${area.width}x${area.height} above=${win.is_above()} sticky=${win.is_on_all_workspaces()}`);
        }
    }
}
