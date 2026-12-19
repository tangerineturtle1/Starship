//! Clicking in the game's menus. In play the mouse's left button is B (it shoots star bits)
//! and the right one spins, but on the Wii a menu is worked by pointing and pressing A, and B
//! goes back: so while the game waits in a menu, the left button is A there and the right one
//! B (`sb4_input::set_menu_pick`), and a click that misses does not go back.
//!
//! The game waits in a menu while, every frame, it asks whether A was pressed on what the
//! remote points at (the save files, a menu's buttons: `8002ab20`), whether B was pressed on
//! the first remote (a menu's "back": `8002a430` on channel 0), or, on the title screen,
//! whether B is held with A ("press A and B": `8002a050` from `804a520c`). In play it asks
//! none of these each frame, so a few frames running of any is a menu.

use sb4_runtime::Cpu;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

unsafe extern "Rust" {
    safe fn orig_fn_8002ab20(c: &mut Cpu);
    safe fn orig_fn_8002a430(c: &mut Cpu);
    safe fn orig_fn_8002a050(c: &mut Cpu);
}

/// The game asked one of the menus' questions since the first remote was last read.
static ASKED: AtomicBool = AtomicBool::new(false);
/// Reads of the first remote running, each after a frame that asked.
static ASKING_FRAMES: AtomicU32 = AtomicU32::new(0);
/// Frames running that make a menu: more than one, so that a question asked once in play
/// (when B is pressed) is not one.
const MENU_AFTER: u32 = 2;

/// Called as the first remote is read, once a frame: whether the frame before asked, and so
/// whether the left button is A now.
pub fn before_read() {
    let frames = if ASKED.swap(false, Ordering::Relaxed) { ASKING_FRAMES.load(Ordering::Relaxed).saturating_add(1) } else { 0 };
    ASKING_FRAMES.store(frames, Ordering::Relaxed);
    let picking = frames >= MENU_AFTER;
    if picking != sb4_input::menu_pick() {
        sb4_input::set_menu_pick(picking);
        eprintln!("{}", if picking { "[input] in a menu: the mouse's left button is A, its right one B" } else { "[input] in play: the mouse's buttons are as bound" });
    }
}

/// The menus' "was A pressed on what is pointed at" (`() -> bool`, the first remote).
#[unsafe(no_mangle)]
pub fn hle_menu_decide(c: &mut Cpu) {
    ASKED.store(true, Ordering::Relaxed);
    orig_fn_8002ab20(c);
}

/// "Was B pressed on remote `chan`" (`(chan) -> bool`): on the first remote, a menu's "back".
#[unsafe(no_mangle)]
pub fn hle_core_pad_trigger_b(c: &mut Cpu) {
    if c.r[3] == 0 {
        ASKED.store(true, Ordering::Relaxed);
    }
    orig_fn_8002a430(c);
}

/// Where the title screen's "press A and B" asks whether B is held returns to.
const TITLE_ASKS_B: u32 = 0x804a_5210;

/// "Is B held on remote `chan`" (`(chan) -> bool`): from the title screen, its "press A and B".
#[unsafe(no_mangle)]
pub fn hle_core_pad_button_b(c: &mut Cpu) {
    if c.lr == TITLE_ASKS_B {
        ASKED.store(true, Ordering::Relaxed);
    }
    orig_fn_8002a050(c);
}
