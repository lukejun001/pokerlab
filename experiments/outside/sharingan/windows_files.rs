//! What SHARINGAN takes from Unix, for Windows: reading and writing at a place in a file, and a file as read-only memory.
use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::windows::{fs::FileExt as Seek, io::AsRawHandle};

pub trait FileExt {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
    fn write_all_at(&self, buf: &[u8], offset: u64) -> io::Result<()>;
}

impl FileExt for File {
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match self.seek_read(buf, offset)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                n => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
            }
        }
        Ok(())
    }
    fn write_all_at(&self, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
        while !buf.is_empty() {
            match self.seek_write(buf, offset)? {
                0 => return Err(io::ErrorKind::WriteZero.into()),
                n => {
                    buf = &buf[n..];
                    offset += n as u64;
                }
            }
        }
        Ok(())
    }
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateFileMappingW(file: *mut c_void, security: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> *mut c_void;
    fn MapViewOfFile(mapping: *mut c_void, access: u32, high: u32, low: u32, len: usize) -> *mut c_void;
    fn UnmapViewOfFile(view: *const c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

/// The whole file, read-only. The view keeps the mapping alive after its handle is closed.
pub fn map(file: &File, len: usize) -> io::Result<*const u8> {
    // SAFETY: a valid handle; both results are checked.
    unsafe {
        let mapping = CreateFileMappingW(file.as_raw_handle() as *mut c_void, std::ptr::null(), 2, 0, 0, std::ptr::null());
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = MapViewOfFile(mapping, 4, 0, 0, len);
        let error = io::Error::last_os_error();
        CloseHandle(mapping);
        if view.is_null() { Err(error) } else { Ok(view as *const u8) }
    }
}

/// # Safety
/// `view` must come from [`map`] and not be used any more.
pub unsafe fn unmap(view: *const u8) {
    UnmapViewOfFile(view as *const c_void);
}
