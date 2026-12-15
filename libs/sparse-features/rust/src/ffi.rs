//! The slice of xla/ffi/api/c_api.h (API 0.4) the handlers touch, field for field, and helpers over it.
// The types mirror C's layout and names, so fields the handlers never read still have to exist.
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_void};
use std::slice;

pub type XLA_FFI_DataType = c_int;
pub const XLA_FFI_DataType_F32: XLA_FFI_DataType = 11;
pub const XLA_FFI_Extension_Metadata: c_int = 1;
pub const XLA_FFI_Error_Code_INVALID_ARGUMENT: c_int = 3;
pub const XLA_FFI_API_MAJOR: c_int = 0;
pub const XLA_FFI_API_MINOR: c_int = 4;

pub enum XLA_FFI_Error {}

#[repr(C)]
pub struct XLA_FFI_InternalExtension {
    pub struct_size: usize,
    pub type_: c_int,
    pub next: *mut XLA_FFI_InternalExtension,
}

#[repr(C)]
pub struct XLA_FFI_Api_Version {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub major_version: c_int,
    pub minor_version: c_int,
}

#[repr(C)]
pub struct XLA_FFI_Error_Create_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub message: *const c_char,
    pub errc: c_int,
}

#[repr(C)]
pub struct XLA_FFI_Api {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub api_version: XLA_FFI_Api_Version,
    pub internal_api: *const c_void,
    pub XLA_FFI_Error_Create: Option<unsafe extern "C" fn(*mut XLA_FFI_Error_Create_Args) -> *mut XLA_FFI_Error>,
}

#[repr(C)]
pub struct XLA_FFI_Buffer {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub dtype: XLA_FFI_DataType,
    pub data: *mut c_void,
    pub rank: i64,
    pub dims: *mut i64,
}

#[repr(C)]
pub struct XLA_FFI_Args {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub size: i64,
    pub types: *mut c_int,
    pub args: *mut *mut c_void,
}

// Same layout as Args, the pointer array named rets in C.
pub type XLA_FFI_Rets = XLA_FFI_Args;

#[repr(C)]
pub struct XLA_FFI_CallFrame {
    pub struct_size: usize,
    pub extension_start: *mut XLA_FFI_InternalExtension,
    pub api: *const XLA_FFI_Api,
    pub ctx: *mut c_void,
    pub stage: c_int,
    pub args: XLA_FFI_Args,
    pub rets: XLA_FFI_Rets,
    // attrs and future follow; unused here.
}

#[repr(C)]
pub struct XLA_FFI_Metadata {
    pub struct_size: usize,
    pub api_version: XLA_FFI_Api_Version,
    pub traits: u32,
}

#[repr(C)]
pub struct XLA_FFI_Metadata_Extension {
    pub extension_base: XLA_FFI_InternalExtension,
    pub metadata: *mut XLA_FFI_Metadata,
}

pub unsafe fn error(frame: *mut XLA_FFI_CallFrame, msg: &'static [u8]) -> *mut XLA_FFI_Error {
    let api = (*frame).api;
    let mut args: XLA_FFI_Error_Create_Args = std::mem::zeroed();
    args.struct_size = std::mem::size_of::<XLA_FFI_Error_Create_Args>();
    args.message = msg.as_ptr() as *const _;
    args.errc = XLA_FFI_Error_Code_INVALID_ARGUMENT;
    ((*api).XLA_FFI_Error_Create.unwrap())(&mut args)
}

/// Answers XLA's metadata query; true if this call was one.
pub unsafe fn metadata(frame: *mut XLA_FFI_CallFrame) -> bool {
    let ext = (*frame).extension_start;
    if ext.is_null() || (*ext).type_ != XLA_FFI_Extension_Metadata {
        return false;
    }
    let md = (*(ext as *mut XLA_FFI_Metadata_Extension)).metadata;
    (*md).api_version.major_version = XLA_FFI_API_MAJOR;
    (*md).api_version.minor_version = XLA_FFI_API_MINOR;
    (*md).traits = 0;
    true
}

pub struct Buf {
    pub data: *mut u8,
    pub dims: Vec<i64>,
    pub dtype: XLA_FFI_DataType,
}

unsafe fn buffer(ptr: *mut c_void) -> Buf {
    let b = ptr as *mut XLA_FFI_Buffer;
    Buf { data: (*b).data as *mut u8, dims: slice::from_raw_parts((*b).dims, (*b).rank as usize).to_vec(), dtype: (*b).dtype }
}

pub unsafe fn arg(frame: *mut XLA_FFI_CallFrame, i: usize) -> Buf {
    buffer(*(*frame).args.args.add(i))
}

pub unsafe fn ret(frame: *mut XLA_FFI_CallFrame, i: usize) -> Buf {
    buffer(*(*frame).rets.args.add(i))
}

