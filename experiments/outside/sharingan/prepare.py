"""prepare.py SOURCE: adds our two files to a checkout of poker-sharingan (6a11d9b) and lets Windows use them. Strategy, rules and decisions stay as they are.
Every place must be found exactly once, or nothing is changed. Running it again changes nothing."""
import pathlib
import shutil
import sys

here, src = pathlib.Path(__file__).parent, pathlib.Path(sys.argv[1])
blueprint = src / "sharingan-1/blueprint/src"
UNIX = "#[cfg(unix)]\n"
CHANGES = {
    blueprint / "compact.rs": [
        ("use std::os::fd::AsRawFd;\nuse std::os::unix::fs::FileExt;\n",
         "#[cfg(windows)]\nuse crate::windows_files::{map, unmap, FileExt};\n" + UNIX + "use std::os::fd::AsRawFd;\n" + UNIX + "use std::os::unix::fs::FileExt;\n"),
        ('extern "C" {\n    fn mmap(', UNIX + 'extern "C" {\n    fn mmap('),
        ("        // PROT_READ = 1, MAP_PRIVATE = 2 on Linux and macOS.\n        // SAFETY: valid fd, length from metadata; failure is checked.\n        let p = unsafe {",
         "        #[cfg(windows)]\n        return Ok(Mmap { ptr: map(&f, len)?, len });\n        " + UNIX +
         "        {\n        // PROT_READ = 1, MAP_PRIVATE = 2 on Linux and macOS.\n        // SAFETY: valid fd, length from metadata; failure is checked.\n        let p = unsafe {"),
        ("        Ok(Mmap { ptr: p as *const u8, len })\n    }\n", "        Ok(Mmap { ptr: p as *const u8, len })\n        }\n    }\n"),
        ("            // SAFETY: advisory call on our own mapping.\n            unsafe {", "            // SAFETY: advisory call on our own mapping.\n            #[cfg(unix)]\n            unsafe {"),
        ("            // SAFETY: range inside our mapping.\n            unsafe {", "            // SAFETY: range inside our mapping.\n            #[cfg(unix)]\n            unsafe {"),
        ("            // SAFETY: unmapping exactly what we mapped.\n            unsafe {",
         "            // SAFETY: unmapping exactly what we mapped.\n            #[cfg(windows)]\n            unsafe { unmap(self.ptr) };\n            #[cfg(unix)]\n            unsafe {"),
    ],
    blueprint / "snapshot.rs": [("use std::os::unix::fs::FileExt;\n", "#[cfg(windows)]\nuse crate::windows_files::FileExt;\n" + UNIX + "use std::os::unix::fs::FileExt;\n")],
    blueprint / "lib.rs": [("pub mod compact;\n", "pub mod compact;\n#[cfg(windows)]\nmod windows_files;\n")],
}


def main() -> int:
    if (blueprint / "windows_files.rs").exists():
        print("already prepared")
    else:
        new = {}
        for path, pairs in CHANGES.items():
            text = path.read_text(encoding="utf-8")
            for old, put in pairs:
                if text.count(old) != 1:
                    raise SystemExit(f"{path.name}: found {text.count(old)} times: {old[:60]!r}")
                text = text.replace(old, put)
            new[path] = text
        for path, text in new.items():
            path.write_text(text, encoding="utf-8", newline="\n")
        shutil.copy(here / "windows_files.rs", blueprint)
    (src / "sharingan-1/serve/src/bin").mkdir(exist_ok=True)
    shutil.copy(here / "lines.rs", src / "sharingan-1/serve/src/bin/lines.rs")
    print("ready: cargo build --release --locked -p sharingan-serve --bin lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
