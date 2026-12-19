// A release build has no console window of its own.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use sb4_launcher::app::{self, Options};
use sb4_launcher::assets;
use sb4_launcher::gamefiles::GameDir;
use sb4_launcher::state::Screen;
use std::path::{Path, PathBuf};

const USAGE: &str = "\
sb4-launcher [options]: the FaceShip launcher

  --settings <file>              use this settings file instead of the default one
  --silent                       do not open an audio device
  --list-assets <folder> [text]  list the fonts, pictures and sounds found in an extracted
                                 game folder; with [text], also list every picture and sound
                                 in archives whose path contains it
  --dump-assets <folder> <text> <out>
                                 write those pictures (PNG) and sounds (WAV) to <out>
  --dump-prompts <folder> <out> [<pack folder>]
                                 write every button prompt picture on one sheet (PNG), at the
                                 game's size and, with a built HD texture pack, at the pack's
  --write-icon <folder> <out.ico | out.png | out.icns>
                                 write the game's picture of the player's ship as a Windows
                                 icon, as a macOS one for a name ending in .icns, or as a
                                 picture for a name ending in .png (the icon for Linux
                                 desktops, 256 pixels across); saved as launcher/icon.ico it
                                 becomes the program file's icon the next time the launcher
                                 is built, and `sb4 app` puts the .icns in the app as its icon
  --write-game-icon <folder> <out.ico | out.png | out.icns>
                                 write the game's own icon (its save file's: Mario and a Luma)
                                 the same way; saved as game/app/icon.ico it becomes the game
                                 program's icon the next time the game is built (a .png
                                 beside the game, sb4-game.png, is its window's icon on Linux)

  --check-updates                ask GitHub (through git) for a new version and say what was found
  --install-update               the same, and then install it as the Updates screen does: get the
                                 new source into this checkout and build it with `sb4 build`,
                                 printing each step (needs the extracted game folder in the settings)

Options for scripted screenshots:
  --screenshot <file.png>        save a picture of the window, then quit
  --page <name>                  open on a screen: home, files, music, updates, settings, or a
                                 settings page: display, graphics, audio, controls, vr; or
                                 playing, the screen shown while the game runs (without
                                 starting it)
  --updates-state <name>         show the Updates screen in a state that is hard to reach:
                                 uptodate, norelease, available, changes, checking, updating,
                                 done, failed, offline, signin, interrupted, notcheckout
  --play                         press Play once the window is up
  --open-list <name>             open a drop-down list: monitor, resolution, refresh, audio_device
  --size <width>x<height>        window size in points
  --scroll <points>              scroll the screen's rows this far down (past their end shows
                                 nothing)
  --pointer <x>,<y>              draw the pointer at this position
  --pointer-held                 draw it closed, as while the mouse button is held
  --nand <folder>                keep the game's save in this storage folder
  --dolphin <folder>             look for Dolphin's save in this user folder only
  --save-list <name>             open a save list on the Game Files screen: import, options,
                                 restore
  --import-save <file>           import this save as if it had been picked
  --own-game-only                before changing the save, do not look for game programs that
                                 were started elsewhere
  --game-arg <argument>          pass one more argument to the game program when it is started
                                 (repeat for several, as `--game-arg --mute`)
";

/// The game's own icon: the one its save file shows (Mario and a Luma, 48 pixels).
const GAME_ICON: &str = "ObjectData/SaveIconBanner.arc:SaveIcon00.bti";

/// Lets a release build (which has no console) print to the terminal it was started from. False
/// when it was not started from one: nobody sees what is printed then.
fn attach_console() -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
        // SAFETY: AttachConsole has no preconditions; failure (no parent console) is harmless.
        unsafe { AttachConsole(ATTACH_PARENT_PROCESS) != 0 }
    }
    #[cfg(not(windows))]
    true
}

fn game_dir(folder: &str) -> Result<GameDir, String> {
    GameDir::locate(Path::new(folder)).ok_or_else(|| {
        format!("{folder}: no game files here (expected the folder that holds 'files' and 'sys')")
    })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut options = Options::default();
    let mut update_run = None;
    let mut i = 0;
    let value = |i: &mut usize, name: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .ok_or_else(|| format!("{name} needs a value\n\n{USAGE}"))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                attach_console();
                println!("{USAGE}");
                return Ok(());
            }
            "--settings" => {
                options.settings_path = Some(PathBuf::from(value(&mut i, "--settings")?))
            }
            "--silent" => options.silent = true,
            "--screenshot" => {
                options.screenshot = Some(PathBuf::from(value(&mut i, "--screenshot")?))
            }
            "--page" => {
                let name = value(&mut i, "--page")?;
                if name.eq_ignore_ascii_case("playing") {
                    options.pretend_running = true;
                } else {
                    options.page = Some(
                        Screen::from_name(&name).ok_or_else(|| format!("unknown page `{name}`"))?,
                    );
                }
            }
            "--updates-state" => options.pretend_update = Some(value(&mut i, "--updates-state")?),
            flag @ ("--check-updates" | "--install-update") => update_run = Some(flag == "--install-update"),
            "--play" => options.press_play = true,
            "--pointer-held" => options.pointer_held = true,
            "--open-list" => options.open_list = Some(value(&mut i, "--open-list")?),
            "--nand" => options.nand = Some(PathBuf::from(value(&mut i, "--nand")?)),
            "--dolphin" => options.dolphin = Some(PathBuf::from(value(&mut i, "--dolphin")?)),
            "--own-game-only" => options.own_game_only = true,
            "--game-arg" => options.game_args.push(value(&mut i, "--game-arg")?),
            "--wait-game" => {
                let cfg_fd: i32 = value(&mut i, "--wait-game")?
                    .parse()
                    .map_err(|_| "--wait-game requires a file descriptor".to_string())?;
                let exit_fd: i32 = value(&mut i, "--wait-game")?
                    .parse()
                    .map_err(|_| "--wait-game requires a file descriptor".to_string())?;
                #[cfg(not(any(windows, target_os = "macos")))]
                return app::run_game_waiter(cfg_fd, exit_fd);
                #[cfg(any(windows, target_os = "macos"))]
                {
                    let _ = (cfg_fd, exit_fd);
                    return Err("--wait-game is only used on Linux".into());
                }
            }
            "--save-list" => options.save_list = Some(value(&mut i, "--save-list")?),
            "--import-save" => options.import_save = Some(PathBuf::from(value(&mut i, "--import-save")?)),
            "--size" => {
                let text = value(&mut i, "--size")?;
                let parsed = text
                    .split_once('x')
                    .and_then(|(w, h)| Some((w.parse::<f32>().ok()?, h.parse::<f32>().ok()?)));
                options.size = Some(
                    parsed.ok_or_else(|| format!("--size wants <width>x<height>, got `{text}`"))?,
                );
            }
            "--scroll" => {
                let text = value(&mut i, "--scroll")?;
                let points = text.parse::<f32>().ok().filter(|p| p.is_finite() && *p >= 0.0);
                sb4_look::page::set_shot_scroll(
                    points.ok_or_else(|| format!("--scroll wants a number of points, got `{text}`"))?,
                );
            }
            "--pointer" => {
                let text = value(&mut i, "--pointer")?;
                let parsed = text
                    .split_once(',')
                    .and_then(|(x, y)| Some((x.parse::<f32>().ok()?, y.parse::<f32>().ok()?)));
                options.pointer_at =
                    Some(parsed.ok_or_else(|| format!("--pointer wants <x>,<y>, got `{text}`"))?);
            }
            "--list-assets" => {
                attach_console();
                let game = game_dir(&value(&mut i, "--list-assets")?)?;
                let filter = args.get(i + 1).filter(|a| !a.starts_with("--"));
                print!("{}", assets::list_assets(&game, filter.map(String::as_str)));
                return Ok(());
            }
            "--dump-assets" => {
                attach_console();
                let game = game_dir(&value(&mut i, "--dump-assets")?)?;
                let filter = value(&mut i, "--dump-assets")?;
                let out = PathBuf::from(value(&mut i, "--dump-assets")?);
                let written =
                    assets::dump_assets(&game, &filter, &out).map_err(|e| e.to_string())?;
                println!("wrote {written} files to {}", out.display());
                return Ok(());
            }
            "--dump-prompts" => {
                attach_console();
                let game = game_dir(&value(&mut i, "--dump-prompts")?)?;
                let out = PathBuf::from(value(&mut i, "--dump-prompts")?);
                // From the HD texture pack too, when one is named or built beside the program.
                let named = args.get(i + 1).filter(|a| !a.starts_with("--")).map(PathBuf::from);
                let exe_dir = sb4_launcher::state::launcher_dir();
                let pack = named.or_else(|| exe_dir.as_deref().and_then(sb4_launcher::state::find_hd_pack));
                sb4_launcher::formats::hd::use_pack(pack.as_deref());
                let written = assets::dump_prompts(&game, &out).map_err(|e| e.to_string())?;
                println!("wrote {written} sheets to {}", out.display());
                return Ok(());
            }
            flag @ ("--write-icon" | "--write-game-icon") => {
                attach_console();
                let game = game_dir(&value(&mut i, flag)?)?;
                let out = PathBuf::from(value(&mut i, flag)?);
                // From the HD texture pack's copy of the picture, when the pack is built.
                let exe_dir = sb4_launcher::state::launcher_dir();
                let pack = exe_dir.as_deref().and_then(sb4_launcher::state::find_hd_pack);
                sb4_launcher::formats::hd::use_pack(pack.as_deref());
                let picture = match flag {
                    "--write-icon" => assets::ship_picture(&game).ok_or("the game's picture of the ship was not found in that folder"),
                    _ => assets::load_image(&game, GAME_ICON).ok_or("the game's save-file icon was not found in that folder"),
                };
                let picture = picture?;
                if picture.width != picture.height {
                    return Err("the icon picture is not square".into());
                }
                let pixels = picture.sharpest();
                let named = |ending: &str| out.extension().is_some_and(|e| e.eq_ignore_ascii_case(ending));
                let written = if named("icns") {
                    sb4_launcher::icns::write_icns(&out, pixels.width, &pixels.rgba)
                } else if named("png") {
                    sb4_launcher::util::write_icon_png(&out, pixels.width, &pixels.rgba)
                } else {
                    sb4_launcher::util::write_ico(&out, pixels.width, &pixels.rgba)
                };
                written.map_err(|e| format!("{}: {e}", out.display()))?;
                println!("wrote {}", out.display());
                return Ok(());
            }
            other => return Err(format!("unknown option `{other}`\n\n{USAGE}")),
        }
        i += 1;
    }
    if let Some(install) = update_run {
        attach_console();
        let settings = options.settings_path.clone().unwrap_or_else(sb4_settings::Settings::default_path);
        std::process::exit(sb4_launcher::updates::run_from_command_line(&settings, install));
    }
    if options.screenshot.is_some() {
        attach_console();
        return app::run(options);
    }
    // Started from a shortcut, the launcher has only its window to say anything in, and there is
    // none when it cannot open (no graphics driver it can use): the system's own box says why.
    app::run(options).inspect_err(|why| {
        if !attach_console() {
            rfd::MessageDialog::new().set_title(app::WINDOW_TITLE).set_level(rfd::MessageLevel::Error).set_description(why).show();
        }
    })
}

/// Tells Windows that this program draws at each screen's own scaling, before anything is asked
/// about the screens: until then their sizes are given as if nothing were enlarged.
fn handle_scaling() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
        // SAFETY: no preconditions; where it is refused (before Windows 10) the window library
        // does what that Windows allows.
        unsafe {
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }
    }
}

fn main() {
    handle_scaling();
    if let Err(message) = run() {
        attach_console();
        eprintln!("{message}");
        std::process::exit(2);
    }
}
