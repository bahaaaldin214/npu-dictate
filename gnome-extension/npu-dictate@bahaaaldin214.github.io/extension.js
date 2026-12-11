// Places the NPU Dictate widget. A Wayland application cannot choose its own
// position or stay above other windows, so the shell does it for this one window.
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

const APP_ID = 'io.github.bahaaaldin214.NpuDictate';
const BOTTOM_GAP = 14;

export default class NpuDictatePlacement extends Extension {
    enable() {
        this._watched = new Map();
        this._createdId = global.display.connect('window-created', (_display, win) => this._watch(win));
        for (const actor of global.get_window_actors())
            this._watch(actor.meta_window);
    }

    disable() {
        global.display.disconnect(this._createdId);
        this._createdId = null;
        for (const win of [...this._watched.keys()])
            this._unwatch(win);
        this._watched = null;
    }

    _watch(win) {
        if (!win || this._watched.has(win))
            return;
        const update = () => this._update(win);
        this._watched.set(win, [
            win.connect('notify::wm-class', update),
            win.connect('notify::gtk-application-id', update),
            win.connect('shown', update),
            win.connect('size-changed', update),
            win.connect('unmanaged', () => this._unwatch(win)),
        ]);
        update();
    }

    _unwatch(win) {
        for (const id of this._watched.get(win) ?? [])
            win.disconnect(id);
        this._watched.delete(win);
    }

    _update(win) {
        const ids = [win.get_gtk_application_id(), win.get_wm_class()];
        if (!ids.includes(APP_ID)) {
            // Some other application's window: stop listening once it has identified itself.
            if (ids.some(id => id))
                this._unwatch(win);
            return;
        }
        const frame = win.get_frame_rect();
        if (frame.width <= 1 || frame.height <= 1)
            return;
        if (!win.is_above())
            win.make_above();
        if (!win.is_on_all_workspaces())
            win.stick();
        // The screen the pointer is on, so the widget appears where you are working.
        const area = Main.layoutManager.getWorkAreaForMonitor(global.display.get_current_monitor());
        const x = area.x + Math.round((area.width - frame.width) / 2);
        const y = area.y + area.height - frame.height - BOTTOM_GAP;
        if (frame.x !== x || frame.y !== y)
            win.move_frame(true, x, y);
    }
}
