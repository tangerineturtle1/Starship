//! `sb4-hd-pack`: builds the HD texture pack from the game's own textures.

mod audit;
mod clean;
mod export;
mod fidelity;
mod models;
mod nets;
mod pack;
mod reviewed;
mod scan;
mod sheet;
mod stock;
mod trial;
mod upscale;
mod weights;

// The BC7 compressor's prebuilt objects (intel_tex_2's ISPC kernels) refer to the C++ runtime's
// exception personality, which nothing else links on Linux: linkers that drop unreferenced
// libraries (rust-lld, the default for Rust on Linux now) then fail on it.
#[cfg(target_os = "linux")]
#[link(name = "stdc++")]
unsafe extern "C" {}

use burn::tensor::{Device, DeviceKind, Tensor, TensorData};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "\
sb4-hd-pack — HD texture pack builder

USAGE:
  sb4-hd-pack build <game-folder> [--pack <dir>] [--models <dir>] [--model <name>] [--drawn-model <name>]
                    [--alpha-model <name>] [--agreeing-model <name>] [--limit <n>] [--only <text,...>]
                    [--full-precision]
                         Build the HD texture pack (default folders: hd/pack and hd/models).
                         --drawn-model is the faithful model that draws strong lines; finer
                         detail is kept where it, --model (made for material surfaces) and
                         --agreeing-model all draw it; --alpha-model draws transparency and
                         font glyph sheets.
                         Downloads the models the first time and checks their SHA-256.
                         Resumes where an earlier build stopped; does nothing when up to date.
                         The models run in half precision on a graphics card that can, as long
                         as they draw what they do in full precision on a test picture;
                         --full-precision runs them in full precision all the same (slower).
                         --limit and --only (file or texture names containing any of the texts)
                         build part of the pack, for trying things out
  sb4-hd-pack audit <game-folder> [--pack <dir>] [--worst <n>] [--min-detail <0-255>] [--sheets <out-folder>] [--by-excess] [--spread] [--only <text,...>]
                         Compare each HD copy, at the original's size, with the original, and list
                         the textures whose fine detail (grain, dither) it kept least, or with
                         --by-excess those it strayed from most; --sheets lays them out side by
                         side, the original drawn larger and then the copy. On a pack built before
                         the fidelity pass (layout 2), this shows what the pass would do with each
                         copy, and the sheets show its result too; on a newer pack, what it did,
                         and which textures it left out. --only audits just the textures whose
                         file or name (or key) contains any of the texts
  sb4-hd-pack export <game-folder> <out-folder> [--only <text,...>]
                         Write every texture in the game's files as a PNG, named as a texture
                         pack in the Dolphin emulator's format names its file for it, for making
                         such a pack (a folder outside the repository: the pictures are game
                         data). A texture with painted smaller levels is written with them
                         (`_arb`, `_mip<n>`); index.tsv lists each file with where it is stored.
                         A folder that already holds an export is filled in: files there are
                         left as they are, and index.tsv keeps their lines and gains the new
  sb4-hd-pack models     List the models the pack can be built with
  sb4-hd-pack kits [--dir <dir>] [--all | <kit>...] [--list]
                         Fetch the upscaler kits the game has bindings for (default folder:
                         hd/kits), or with --all every kit, or those named; each file is checked
                         against its pin and kept only if it matches. --list lists the kits
                         instead
  sb4-hd-pack list <game-folder> [text]
                         List the distinct textures (those whose file or name contains <text>)
  sb4-hd-pack stock <game-folder> [pack-dir]
                         One line per distinct texture: where it is held, its format and size, what
                         the pack holds for it (a copy, left as it is and why, nothing), and whether
                         its mip levels are painted
  sb4-hd-pack try <game-folder> <out-folder> [--keys <file>] [--only <text,...>] [--pack <dir>] [--rows <n>] --v <way>...
                         Make the copies of some textures several ways and lay them out side by
                         side after the original (and the copy in --pack). A way is
                         label=model:turns:gate:floor:range:floor:dither (see `clean`); model `rule`
                         is the build's own way (give it the build's treatment, 1:2:1:0.15:2:2.5),
                         `rule+<model>` with one more network agreeing, `gentle` that held closer,
                         `smooth` the plain smooth enlargement, and models joined by `+` what
                         those networks agree on; `/<model>` after any of them names the network
                         for transparency (one in place of the build's for `rule` and `gentle`)
  sb4-hd-pack find <game-folder> <bytes-file>...
                         Say which of the game's files (inside archives too) hold the bytes of each
                         given file: where a texture the game binds comes from
  sb4-hd-pack compare <game-folder> <out-folder> <samples.txt> [--alpha <model-file>] <model-file>...
                         Upscale sample textures with each model and lay them out side by side.
                         Each line of samples.txt is `<text in the file path>|<texture name>`.
                         Transparency and glyph sheets go through --alpha, else each model itself
  sb4-hd-pack raw <model> <input.f32> <height> <width> <output.f32>
                         Run a model on raw 32-bit floats [3, H, W] (for checking against a reference)
  sb4-hd-pack bench <model> [size]
                         Time a model on a size x size input";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The GPU the networks run on: the default Vulkan device, or Metal's on macOS.
#[cfg(not(target_os = "macos"))]
fn gpu() -> Device {
    Device::vulkan(DeviceKind::DefaultDevice)
}

#[cfg(target_os = "macos")]
fn gpu() -> Device {
    Device::metal(DeviceKind::DefaultDevice)
}

fn load_net(path: &str, device: &Device) -> Result<nets::Net, String> {
    let w = weights::Weights::load(Path::new(path))?;
    let net = nets::Net::load(&w, device)?;
    eprintln!("{path}: {} {}x", net.kind(), net.scale());
    Ok(net)
}

fn run(args: &[String]) -> Result<(), String> {
    let arg = |i: usize| args.get(i).map(String::as_str).ok_or_else(|| USAGE.to_string());
    match args.first().map(String::as_str) {
        Some("raw") => {
            let device = gpu();
            let net = load_net(arg(1)?, &device)?;
            let bytes = std::fs::read(arg(2)?).map_err(|e| e.to_string())?;
            let h: usize = arg(3)?.parse().map_err(|_| "bad height")?;
            let w: usize = arg(4)?.parse().map_err(|_| "bad width")?;
            let values: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            if values.len() != 3 * h * w {
                return Err(format!("{} values, expected {}", values.len(), 3 * h * w));
            }
            let x = Tensor::<4>::from_data(TensorData::new(values, [1, 3, h, w]), &device);
            let y = net.forward(x);
            let out: Vec<f32> = y.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))?;
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(arg(5)?, bytes).map_err(|e| e.to_string())
        }
        Some("list") => {
            let root = scan::game_root(Path::new(arg(1)?)).ok_or("no game files (sys/main.dol and files/) there")?;
            let filter = args.get(2).map(|f| f.to_ascii_lowercase());
            let found = scan::scan(&root);
            let mut texels = 0u64;
            for f in &found {
                let t = &f.texture;
                texels += t.width as u64 * t.height as u64;
                let place = format!("{}|{}", t.source, t.name);
                if filter.as_ref().is_some_and(|q| !place.to_ascii_lowercase().contains(q)) {
                    continue;
                }
                println!(
                    "{:016x} {place} fmt {} {}x{} levels {} wrap {:?}/{:?} uses {}",
                    f.key, t.format, t.width, t.height, t.levels, t.wrap_s, t.wrap_t, f.uses.len()
                );
            }
            eprintln!("{} distinct textures, {:.1} M texels", found.len(), texels as f64 / 1e6);
            Ok(())
        }
        Some("stock") => {
            let root = scan::game_root(Path::new(arg(1)?)).ok_or("no game files (sys/main.dol and files/) there")?;
            let pack = args.get(2).map(String::as_str).unwrap_or("hd/pack");
            print!("{}", stock::table(&scan::scan(&root), Path::new(pack)));
            Ok(())
        }
        Some("try") => try_command(args),
        Some("find") => find(arg(1)?, &args[2..]),
        Some("compare") => compare(args),
        Some("audit") => audit_command(args),
        Some("export") => export::command(args),
        Some("build") => build(args),
        Some("kits") => sb4_kits::command(&args[1..]),
        Some("models") => {
            for m in models::MODELS {
                let default = match m.id {
                    id if id == models::DEFAULT => " (default for surfaces)",
                    id if id == models::DEFAULT_DRAWN => " (default for drawn art)",
                    id if id == models::DEFAULT_ALPHA => " (default for transparency)",
                    id if id == models::DEFAULT_AGREEING => " (default second faithful model)",
                    _ => "",
                };
                println!("{:<24} {}{default}", m.id, m.about);
            }
            Ok(())
        }
        Some("bench") => {
            let device = gpu();
            let net = load_net(arg(1)?, &device)?;
            let size: usize = args.get(2).map(|s| s.parse()).transpose().map_err(|_| "bad size")?.unwrap_or(128);
            let values: Vec<f32> = (0..3 * size * size).map(|i| ((i * 7919) % 255) as f32 / 255.0).collect();
            for run in 0..4 {
                let x = Tensor::<4>::from_data(TensorData::new(values.clone(), [1, 3, size, size]), &device);
                let t = Instant::now();
                let y = net.forward(x);
                let out: Vec<f32> = y.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))?;
                let s = t.elapsed().as_secs_f64();
                eprintln!(
                    "run {run}: {size}x{size} in {:.3} s ({:.0} input pixels/s, checksum {:.3})",
                    s,
                    (size * size) as f64 / s,
                    out.iter().map(|v| *v as f64).sum::<f64>() / out.len() as f64
                );
            }
            Ok(())
        }
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    }
}

/// Upscales the textures `samples.txt` names with each model, and writes the results side by side
/// (first column: the original drawn larger with bilinear filtering, as the console would).
fn compare(args: &[String]) -> Result<(), String> {
    let [_, game, out, samples, rest @ ..] = args else { return Err(USAGE.into()) };
    let (alpha, models) = match rest {
        [flag, path, models @ ..] if flag == "--alpha" => (Some(path), models),
        models => (None, models),
    };
    if models.is_empty() {
        return Err(USAGE.into());
    }
    let root = scan::game_root(Path::new(game)).ok_or("no game files (sys/main.dol and files/) there")?;
    let out = Path::new(out);
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let wanted: Vec<(String, String)> = std::fs::read_to_string(samples)
        .map_err(|e| format!("{samples}: {e}"))?
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_once('|').map(|(a, b)| (a.trim().to_string(), b.trim().to_string())))
        .collect();
    let found = scan::scan(&root);
    let mut picked = Vec::new();
    for (file, name) in &wanted {
        match found.iter().find(|f| f.texture.source.contains(file.as_str()) && f.texture.name == *name) {
            Some(f) => picked.push(f),
            None => eprintln!("not found: {file}|{name}"),
        }
    }
    let device = gpu();
    let alpha_net = alpha.map(|path| load_net(path, &device)).transpose()?;
    let originals: Vec<upscale::Rgba> = picked.iter().map(|f| upscale::decode_level(&f.texture, 0)).collect();
    let mut columns: Vec<Vec<upscale::Rgba>> = vec![originals
        .iter()
        .zip(&picked)
        .map(|(img, f)| upscale::bilinear(img, 4, (f.texture.wrap_s, f.texture.wrap_t)))
        .collect()];
    for model in models {
        let net = load_net(model, &device)?;
        if alpha_net.as_ref().is_some_and(|a| a.scale() != net.scale()) {
            return Err(format!("{model} and the --alpha model upscale by different amounts"));
        }
        let up = upscale::Upscaler { net: &net, drawn_net: &net, alpha_net: &net, device: &device, pad: 16, tile: 256, treatment: clean::Treatment::RAW, agreeing: Vec::new() };
        let alpha = alpha_net.as_ref().unwrap_or(&net);
        let started = Instant::now();
        let mut column = Vec::new();
        for (img, f) in originals.iter().zip(&picked) {
            let t = &f.texture;
            column.push(up.upscale_with(img, upscale::kind_of(t, &f.uses, img), (t.wrap_s, t.wrap_t), &[&net], &[alpha]));
        }
        eprintln!("  {} textures in {:.1} s", column.len(), started.elapsed().as_secs_f64());
        columns.push(column);
    }
    // Full-size results, one file per texture and column.
    for (i, f) in picked.iter().enumerate() {
        for (c, column) in columns.iter().enumerate() {
            sheet::write_png(&out.join(format!("{i:02}-{c}.png")), &column[i])?;
        }
        println!("{i:02}: {}|{} ({}x{}, format {})", f.texture.source, f.texture.name, f.texture.width, f.texture.height, f.texture.format);
    }
    // Sheets of six rows, each texture cut to its busiest 128 x 128 texels (512 x 512 shown).
    for (n, chunk) in (0..picked.len()).collect::<Vec<_>>().chunks(6).enumerate() {
        let mut s = sheet::Sheet::new();
        for &i in chunk {
            let (x, y, w, h) = sheet::busiest_window(&originals[i], 128);
            s.push_row(columns.iter().map(|col| sheet::crop(&col[i], x * 4, y * 4, w * 4, h * 4)).collect());
        }
        sheet::write_png(&out.join(format!("sheet-{n}.png")), &s.render())?;
    }
    Ok(())
}

/// `audit`: lists the textures whose HD copies kept the least of their fine detail, or strayed
/// furthest from their originals, and what the fidelity pass makes of them.
fn audit_command(args: &[String]) -> Result<(), String> {
    let mut game = None;
    let mut pack_dir = "hd/pack".to_string();
    let mut worst = 40usize;
    let mut min_detail = 2.0f32;
    let mut sheets: Option<String> = None;
    let mut by_excess = false;
    let mut spread = false;
    let mut only: Vec<String> = Vec::new();
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--pack" => pack_dir = value()?,
            "--worst" => worst = value()?.parse().map_err(|_| "bad --worst")?,
            "--min-detail" => min_detail = value()?.parse().map_err(|_| "bad --min-detail")?,
            "--sheets" => sheets = Some(value()?),
            "--by-excess" => by_excess = true,
            "--spread" => spread = true,
            "--only" => only = only_texts(&value()?),
            other if !other.starts_with("--") && game.is_none() => game = Some(other.to_string()),
            other => return Err(format!("unknown argument {other}\n\n{USAGE}")),
        }
    }
    let root = scan::game_root(Path::new(&game.ok_or(USAGE)?)).ok_or("no game files (sys/main.dol and files/) there")?;
    let mut found = scan::scan(&root);
    keep_only(&mut found, &only);
    let pack = Path::new(&pack_dir);
    // A pack from before the fidelity pass holds the network's own copies.
    let raw = pack::built_version(pack).is_some_and(|v| v < 3);
    let started = Instant::now();
    let audits = audit::audit_all(&found, pack);
    eprintln!(
        "{} copies audited in {:.0} s ({})",
        audits.len(),
        started.elapsed().as_secs_f64(),
        if raw { "the network's own, from before the fidelity pass" } else { "as the fidelity pass left them" }
    );
    if !raw {
        let left_out: Vec<&scan::Found> = found.iter().filter(|f| pack::left_out_marker(pack, f.key).is_file()).collect();
        eprintln!("  left out by the fidelity pass (the game keeps the original): {}", left_out.len());
        for f in left_out {
            println!("{:016x} left out  {}|{}", f.key, f.texture.source, f.texture.name);
        }
    }
    for (low, high) in [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, f32::INFINITY)] {
        let n = audits.iter().filter(|a| a.measure.detail >= min_detail && (low..high).contains(&a.measure.kept)).count();
        eprintln!("  fine detail kept {low:.2} to {high:.2}: {n}");
    }
    for (low, high) in [(f32::NEG_INFINITY, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 12.0), (12.0, f32::INFINITY)] {
        let n = audits.iter().filter(|a| (low..high).contains(&a.measure.excess)).count();
        eprintln!("  difference beyond plain magnification {low} to {high}: {n}");
    }
    let mut ranked: Vec<&audit::Audit> = if by_excess {
        let mut r: Vec<_> = audits.iter().collect();
        r.sort_by(|a, b| b.measure.excess.total_cmp(&a.measure.excess));
        r
    } else {
        let mut r: Vec<_> = audits.iter().filter(|a| a.measure.detail >= min_detail).collect();
        r.sort_by(|a, b| a.measure.kept.total_cmp(&b.measure.kept));
        r
    };
    if spread && worst > 0 {
        // Evenly spaced through the whole list instead of its worst end.
        let step = ranked.len().div_ceil(worst).max(1);
        ranked = ranked.into_iter().step_by(step).collect();
    }
    ranked.truncate(worst);
    // What the fidelity pass does with a copy of the network's own.
    let verdict = |m: &fidelity::Measure| match m.refusal() {
        _ if !raw => "kept",
        Some(fidelity::Refusal::Noise) => "noise",
        Some(fidelity::Refusal::Redrawn) => "redrawn",
        Some(fidelity::Refusal::Size) => "size",
        None if m.kept < fidelity::GRAIN_LOST => "grain",
        None => "colour",
    };
    for a in &ranked {
        let (f, m) = (&found[a.index], &a.measure);
        let t = &f.texture;
        println!(
            "{:016x} {:7} kept {:.2} detail {:5.1} diff {:5.1} excess {:5.1} noise {:.2}  {}|{} fmt {} {}x{} wrap {:?}/{:?}",
            f.key, verdict(m), m.kept, m.detail, m.difference, m.excess, m.noise, t.source, t.name, t.format, t.width, t.height, t.wrap_s, t.wrap_t
        );
    }
    if let Some(out) = sheets {
        // Rows of the original magnified and the copy; for the network's own copies, also what
        // the fidelity pass makes of them (the original magnified again where it refuses them).
        let out = Path::new(&out);
        std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
        for (n, chunk) in ranked.chunks(8).enumerate() {
            let mut s = sheet::Sheet::new();
            for a in chunk {
                let f = &found[a.index];
                let t = &f.texture;
                let wrap = (t.wrap_s, t.wrap_t);
                let original = upscale::decode_level(t, 0);
                let Some(copy) = audit::copy_of(pack, f) else { continue };
                let big = upscale::bilinear(&original, 4, wrap);
                let mut row = vec![big.clone(), copy.clone()];
                if raw {
                    let kind = upscale::kind_of(t, &f.uses, &original);
                    row.push(fidelity::true_to(&original, copy.clone(), kind, wrap).unwrap_or_else(|_| big.clone()));
                    let _ = kind;
                }
                let (x, y, w, h) = sheet::busiest_window(&original, 64);
                s.push_row(row.iter().map(|i| sheet::crop(i, x * 4, y * 4, w * 4, h * 4)).collect());
                let name = format!("{:016x}", f.key);
                sheet::write_png(&out.join(format!("{name}-original.png")), &original)?;
                sheet::write_png(&out.join(format!("{name}-copy.png")), &copy)?;
                if let Some(fixed) = row.get(2) {
                    sheet::write_png(&out.join(format!("{name}-fixed.png")), fixed)?;
                }
            }
            sheet::write_png(&out.join(format!("sheet-{n}.png")), &s.render())?;
        }
    }
    Ok(())
}

/// `try`: copies of some textures made several ways, side by side (see [`trial`]).
fn try_command(args: &[String]) -> Result<(), String> {
    let (mut game, mut out) = (None, None);
    let mut pack: Option<String> = None;
    let mut models_dir = "hd/models".to_string();
    let mut only: Vec<String> = Vec::new();
    let mut keys: Option<String> = None;
    let mut variants = Vec::new();
    let mut rows = 6usize;
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--pack" => pack = Some(value()?),
            "--models" => models_dir = value()?,
            "--only" => only = only_texts(&value()?),
            "--keys" => keys = Some(value()?),
            "--rows" => rows = value()?.parse().map_err(|_| "bad --rows")?,
            "--v" => variants.push(trial::Variant::parse(&value()?)?),
            other if !other.starts_with("--") && game.is_none() => game = Some(other.to_string()),
            other if !other.starts_with("--") && out.is_none() => out = Some(other.to_string()),
            other => return Err(format!("unknown argument {other}\n\n{USAGE}")),
        }
    }
    let root = scan::game_root(Path::new(&game.ok_or(USAGE)?)).ok_or("no game files (sys/main.dol and files/) there")?;
    let out = out.ok_or(USAGE)?;
    let mut found = scan::scan(&root);
    keep_only(&mut found, &only);
    // A file of keys, one at the start of each line, in the order to lay them out.
    let picked: Vec<&scan::Found> = match keys {
        Some(file) => {
            let text = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
            let wanted: Vec<u64> = text.lines().filter_map(|l| u64::from_str_radix(l.split_whitespace().next()?, 16).ok()).collect();
            wanted.iter().filter_map(|k| found.iter().find(|f| f.key == *k)).collect()
        }
        None => found.iter().collect(),
    };
    eprintln!("{} textures, {} ways", picked.len(), variants.len());
    trial::run(&picked, &variants, pack.as_deref().map(Path::new), Path::new(&models_dir), Path::new(&out), rows, &gpu())
}

/// `find`: which of the game's files hold the bytes of each of `needles` (files of raw bytes),
/// looking inside Yaz0 and archives.
fn find(game: &str, needles: &[String]) -> Result<(), String> {
    use sb4_assets::{archive::Archive, yaz0};
    let root = scan::game_root(Path::new(game)).ok_or("no game files (sys/main.dol and files/) there")?;
    let needles: Vec<(String, Vec<u8>)> =
        needles.iter().map(|path| std::fs::read(path).map(|bytes| (path.clone(), bytes)).map_err(|e| format!("{path}: {e}"))).collect::<Result<_, _>>()?;
    if needles.is_empty() {
        return Err(USAGE.into());
    }
    if let Some((empty, _)) = needles.iter().find(|(_, bytes)| bytes.is_empty()) {
        return Err(format!("{empty} is empty: nothing to look for"));
    }
    fn look(name: &str, bytes: Vec<u8>, depth: usize, needles: &[(String, Vec<u8>)], found: &mut Vec<String>) {
        let Some(data) = yaz0::decode_if_needed(bytes) else { return };
        for (needle, wanted) in needles {
            // The first 32 bytes lead; a whole match is then checked.
            let lead = &wanted[..wanted.len().min(32)];
            if let Some(at) = data.windows(lead.len()).position(|w| w == lead).filter(|at| data[*at..].starts_with(wanted)) {
                found.push(format!("{needle}: in {name} at {at:#x}"));
            }
        }
        if depth < 8 && matches!(data.get(..4), Some(b"RARC") | Some([0x55, 0xAA, 0x38, 0x2D])) {
            if let Some(archive) = Archive::open(data) {
                for file in &archive.files {
                    look(&format!("{name}:{}", file.path), archive.bytes(file).to_vec(), depth + 1, needles, found);
                }
            }
        }
    }
    fn walk(dir: &Path, needles: &[(String, Vec<u8>)], found: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, needles, found);
            } else if let Ok(bytes) = std::fs::read(&path) {
                look(&path.to_string_lossy(), bytes, 0, needles, found);
            }
        }
    }
    let mut found = Vec::new();
    walk(&root, &needles, &mut found);
    found.sort();
    for line in &found {
        println!("{line}");
    }
    for (needle, _) in needles.iter().filter(|(needle, _)| !found.iter().any(|line| line.starts_with(&format!("{needle}:")))) {
        println!("{needle}: in none of the game's files");
    }
    Ok(())
}

/// The texts of an `--only` list, lowercased.
fn only_texts(list: &str) -> Vec<String> {
    list.split(',').map(|t| t.trim().to_ascii_lowercase()).filter(|t| !t.is_empty()).collect()
}

/// Keeps the textures whose file, name or key contains any of `only` (all of them when empty).
fn keep_only(found: &mut Vec<scan::Found>, only: &[String]) {
    if only.is_empty() {
        return;
    }
    found.retain(|f| {
        let place = format!("{:016x} {}|{}", f.key, f.texture.source, f.texture.name).to_ascii_lowercase();
        only.iter().any(|t| place.contains(t.as_str()))
    });
}

/// `build`: the whole pack, resumably.
fn build(args: &[String]) -> Result<(), String> {
    let mut game = None;
    let mut pack_dir = "hd/pack".to_string();
    let mut models_dir = "hd/models".to_string();
    let mut model_id = models::DEFAULT.to_string();
    let mut drawn_id = models::DEFAULT_DRAWN.to_string();
    let mut alpha_id = models::DEFAULT_ALPHA.to_string();
    let mut agreeing_id = models::DEFAULT_AGREEING.to_string();
    let mut limit = usize::MAX;
    let mut only: Vec<String> = Vec::new();
    let mut full_precision = false;
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--full-precision" => full_precision = true,
            "--pack" => pack_dir = value()?,
            "--models" => models_dir = value()?,
            "--model" => model_id = value()?,
            "--drawn-model" => drawn_id = value()?,
            "--alpha-model" => alpha_id = value()?,
            "--agreeing-model" => agreeing_id = value()?,
            "--limit" => limit = value()?.parse().map_err(|_| "bad --limit")?,
            "--only" => only = only_texts(&value()?),
            other if !other.starts_with("--") && game.is_none() => game = Some(other.to_string()),
            other => return Err(format!("unknown argument {other}\n\n{USAGE}")),
        }
    }
    let game = game.ok_or_else(|| USAGE.to_string())?;
    let root = scan::game_root(Path::new(&game)).ok_or_else(|| format!("no game files (sys/main.dol and files/) in {game}"))?;
    let find = |id: &str| models::find(id).ok_or_else(|| format!("unknown model {id}; `sb4-hd-pack models` lists them"));
    let set = models::Set { surface: find(&model_id)?, drawn: find(&drawn_id)?, alpha: find(&alpha_id)?, agreeing: find(&agreeing_id)? };
    let pack_dir = Path::new(&pack_dir);
    // One build at a time in a pack folder (it also covers the model downloads, which are
    // written to files of their own name): the lock is let go when this function ends.
    let _lock = pack::lock(pack_dir)?;
    // A new pack finished by an earlier build, or cut off in being put in place, is put in place first.
    // (A pack that has to wait is an error: the build and the update say the pack is not finished.)
    if let Some(waiting) = pack::settle(pack_dir)? {
        return Err(waiting);
    }
    let mut found = scan::scan(&root);
    keep_only(&mut found, &only);
    found.truncate(limit);
    // Up to date: finished for these models with every texture there, each made the way the
    // review's list says.
    if let Some(m) = sb4_hd::read_manifest(pack_dir) {
        let stamp = std::fs::read_to_string(pack_dir.join("build.txt")).unwrap_or_default();
        if m.model == set.label()
            && stamp == pack::stamp(&set)
            && found.iter().all(|f| pack::done(pack_dir, f.key) || !needs_file(f))
            // and nothing made another way than the review's list asks now
            && pack::changed(&found, pack_dir, &pack::asked(&found, &reviewed::action)).is_empty()
        {
            eprintln!("[hd-pack] the HD texture pack is up to date ({} textures, {})", m.textures, m.model);
            return Ok(());
        }
    }
    let loading = Instant::now();
    let device = gpu();
    let load = |m: &models::Model| -> Result<nets::Net, String> {
        let weights = models::ensure(m, Path::new(&models_dir))?;
        let started = Instant::now();
        let w = weights::Weights::load(&weights)?;
        let (net, precision) = if full_precision { (nets::Net::load(&w, &device)?, nets::Precision::Full) } else { nets::Net::load_fast(&w, &device)? };
        eprintln!("{}: {} {}x, {precision:?} precision, {:.0} s", weights.display(), net.kind(), net.scale(), started.elapsed().as_secs_f64());
        Ok(net)
    };
    let (net, drawn_net, alpha_net, agreeing_net) = (load(set.surface)?, load(set.drawn)?, load(set.alpha)?, load(set.agreeing)?);
    eprintln!("[hd-pack] models ready in {:.0} s", loading.elapsed().as_secs_f64());
    if [&drawn_net, &alpha_net, &agreeing_net].iter().any(|other| other.scale() != net.scale()) || net.scale() != sb4_hd::SCALE as usize {
        return Err(format!("{} does not upscale every texture {} times", set.label(), sb4_hd::SCALE));
    }
    // (The same model given twice is one network.)
    let agreeing = if set.agreeing.id == set.drawn.id || set.agreeing.id == set.surface.id { Vec::new() } else { vec![&agreeing_net] };
    let up = upscale::Upscaler { net: &net, drawn_net: &drawn_net, alpha_net: &alpha_net, device: &device, pad: 16, tile: 256, treatment: upscale::TREATMENT, agreeing };
    let started = Instant::now();
    // A pack built another way than the finished one is made beside it (`<pack>.next`), which
    // stays in use until the new one is done.
    let work = pack::place(pack_dir, &pack::stamp(&set));
    if work != pack_dir {
        eprintln!("[hd-pack] building the new pack in {}; {} stays in use until it is finished", work.display(), pack_dir.display());
    }
    let summary = pack::build(&found, &up, &work, &set)?;
    eprintln!(
        "[hd-pack] done in {:.0} s: {} textures made again because the review's list changed for them; \
         {} copies made ({} of them gentle, {} smooth; {} made again to be like the rest of their group), \
         {} copies for painted mip levels, {} kept from before, {} textures of one colour, \
         {} left as they are (their copy would show nothing new, or the game reads them as numbers)",
        started.elapsed().as_secs_f64(),
        summary.changed,
        summary.written,
        summary.gentle,
        summary.smooth,
        summary.alike,
        summary.painted,
        summary.kept,
        summary.skipped,
        summary.left
    );
    if work != pack_dir {
        match pack::settle(pack_dir)? {
            Some(waiting) => return Err(waiting),
            None => eprintln!("[hd-pack] the new pack is in place in {}", pack_dir.display()),
        }
    }
    Ok(())
}

/// Whether a texture gets a file in the pack or a marker that it is left as it is (the rest
/// are of one colour).
fn needs_file(f: &scan::Found) -> bool {
    pack::worth_upscaling(&f.texture, &upscale::decode_level(&f.texture, 0))
}
