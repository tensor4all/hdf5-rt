//! Runtime-loading implementation for HDF5.
//!
//! This module provides HDF5 FFI bindings that load the library at runtime
//! using dlopen/dlsym, allowing builds without HDF5 installed.

// Allow C-style naming conventions for FFI types that must match the HDF5 C API
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]

use libloading::{Library, Symbol};
use parking_lot::{Mutex, ReentrantMutex};
use std::fmt;
use std::sync::OnceLock;

// =============================================================================
// Core type definitions (matching HDF5 C API)
// =============================================================================

pub use libc::{
    c_char, c_double, c_float, c_int, c_long, c_uint, c_ulong, c_void, size_t, ssize_t,
};

/// HDF5 object identifier type
pub type hid_t = i64;
/// HDF5 error return type
pub type herr_t = c_int;
/// HDF5 boolean type (`_Bool` in C, 1 byte on all modern systems with `<stdbool.h>`)
pub type hbool_t = u8;
/// HDF5 size type (unsigned)
///
/// HDF5 defines this as `uint64_t`. Windows is LLP64, where `c_ulong` is only
/// 32 bits even on 64-bit targets, so use fixed-width types there.
#[cfg(target_os = "windows")]
pub type hsize_t = u64;
#[cfg(not(target_os = "windows"))]
pub type hsize_t = c_ulong;
/// HDF5 signed size type
///
/// HDF5 defines this as `int64_t`; see [`hsize_t`] for the Windows LLP64 note.
#[cfg(target_os = "windows")]
pub type hssize_t = i64;
#[cfg(not(target_os = "windows"))]
pub type hssize_t = c_long;
/// HDF5 address type
pub type haddr_t = u64;
/// HDF5 tri-state type
pub type htri_t = c_int;
/// Signed external-file offset for `H5Pset_external`/`H5Pget_external`.
///
/// Upstream derives this from the linked library's `H5_SIZEOF_OFF_T`, which the
/// dlopen loader cannot inspect. It therefore follows the target pointer width:
/// `i64` on 64-bit targets (where `off_t` is 8 bytes) and `i32` otherwise.
/// This is an approximation: a 32-bit target whose HDF5 was built with large-file
/// support (64-bit `off_t`), or HDF5 2.x on 32-bit Windows, is not representable
/// and external-file offsets would be wrong. The crate is only tested on 64-bit
/// targets; 32-bit plus large-file HDF5 needs a real `H5_SIZEOF_OFF_T` probe.
#[cfg(target_pointer_width = "64")]
pub type HDoff_t = i64;
#[cfg(not(target_pointer_width = "64"))]
pub type HDoff_t = i32;

/// Invalid HDF5 ID
pub const H5I_INVALID_HID: hid_t = -1;
/// Undefined address
pub const HADDR_UNDEF: haddr_t = !0u64;

// =============================================================================
// Property list constants
// =============================================================================

pub const H5P_DEFAULT: hid_t = 0;
pub const H5P_CRT_ORDER_TRACKED: c_uint = 0x0001;
pub const H5P_CRT_ORDER_INDEXED: c_uint = 0x0002;

// =============================================================================
// Datatype constants
// =============================================================================

/// Variable-length type marker
pub const H5T_VARIABLE: size_t = !0usize;

// =============================================================================
// Dataspace constants
// =============================================================================

pub const H5S_MAX_RANK: usize = 32;
pub const H5S_ALL: hid_t = 0;
pub const H5S_UNLIMITED: hsize_t = !0u64;

// =============================================================================
// File constants
// =============================================================================

pub const H5F_ACC_RDONLY: c_uint = 0x0000;
pub const H5F_ACC_RDWR: c_uint = 0x0001;
pub const H5F_ACC_TRUNC: c_uint = 0x0002;
pub const H5F_ACC_EXCL: c_uint = 0x0004;
pub const H5F_ACC_CREAT: c_uint = 0x0010;
pub const H5F_ACC_SWMR_WRITE: c_uint = 0x0020;
pub const H5F_ACC_SWMR_READ: c_uint = 0x0040;
pub const H5F_ACC_DEFAULT: c_uint = 0xFFFF;
pub const H5F_UNLIMITED: hsize_t = !0u64;
pub const H5F_FAMILY_DEFAULT: hsize_t = 0;

// File scope constants
pub const H5F_SCOPE_LOCAL: c_int = 0;
pub const H5F_SCOPE_GLOBAL: c_int = 1;

// File object types
pub const H5F_OBJ_FILE: c_uint = 0x0001;
pub const H5F_OBJ_DATASET: c_uint = 0x0002;
pub const H5F_OBJ_GROUP: c_uint = 0x0004;
pub const H5F_OBJ_DATATYPE: c_uint = 0x0008;
pub const H5F_OBJ_ATTR: c_uint = 0x0010;
pub const H5F_OBJ_ALL: c_uint = 0x001F;
pub const H5F_OBJ_LOCAL: c_uint = 0x0020;

// =============================================================================
// Object info constants
// =============================================================================

pub const H5O_INFO_BASIC: c_uint = 0x0001;
pub const H5O_INFO_TIME: c_uint = 0x0002;
pub const H5O_INFO_NUM_ATTRS: c_uint = 0x0004;
pub const H5O_INFO_ALL: c_uint = 0x000F;

// Shared message flags
pub const H5O_SHMESG_NONE_FLAG: c_uint = 0x0000;
pub const H5O_SHMESG_SDSPACE_FLAG: c_uint = 0x0001;
pub const H5O_SHMESG_DTYPE_FLAG: c_uint = 0x0002;
pub const H5O_SHMESG_FILL_FLAG: c_uint = 0x0004;
pub const H5O_SHMESG_PLINE_FLAG: c_uint = 0x0008;
pub const H5O_SHMESG_ATTR_FLAG: c_uint = 0x0010;
pub const H5O_SHMESG_ALL_FLAG: c_uint = 0x001F;

// Object copy flags
pub const H5O_COPY_SHALLOW_HIERARCHY_FLAG: c_uint = 0x0001;
pub const H5O_COPY_EXPAND_SOFT_LINK_FLAG: c_uint = 0x0002;
pub const H5O_COPY_EXPAND_EXT_LINK_FLAG: c_uint = 0x0004;
pub const H5O_COPY_EXPAND_REFERENCE_FLAG: c_uint = 0x0008;
pub const H5O_COPY_WITHOUT_ATTR_FLAG: c_uint = 0x0010;
pub const H5O_COPY_PRESERVE_NULL_FLAG: c_uint = 0x0020;
pub const H5O_COPY_MERGE_COMMITTED_DTYPE_FLAG: c_uint = 0x0040;
pub const H5O_COPY_ALL: c_uint = 0x007F;

// =============================================================================
// Error constants
// =============================================================================

pub const H5E_DEFAULT: hid_t = 0;
pub const H5E_WALK_UPWARD: c_int = 0;
pub const H5E_WALK_DOWNWARD: c_int = 1;

// =============================================================================
// Link constants
// =============================================================================

pub const H5L_SAME_LOC: hid_t = 0;

// =============================================================================
// Enums
// =============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum H5I_type_t {
    H5I_UNINIT = -2,
    H5I_BADID = -1,
    H5I_FILE = 1,
    H5I_GROUP = 2,
    H5I_DATATYPE = 3,
    H5I_DATASPACE = 4,
    H5I_DATASET = 5,
    H5I_MAP = 6,
    H5I_ATTR = 7,
    H5I_VFL = 8,
    H5I_VOL = 9,
    H5I_GENPROP_CLS = 10,
    H5I_GENPROP_LST = 11,
    H5I_ERROR_CLASS = 12,
    H5I_ERROR_MSG = 13,
    H5I_ERROR_STACK = 14,
    H5I_SPACE_SEL_ITER = 15,
    H5I_EVENTSET = 16,
    H5I_NTYPES = 17,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_class_t {
    H5T_NO_CLASS = -1,
    H5T_INTEGER = 0,
    H5T_FLOAT = 1,
    H5T_TIME = 2,
    H5T_STRING = 3,
    H5T_BITFIELD = 4,
    H5T_OPAQUE = 5,
    H5T_COMPOUND = 6,
    H5T_REFERENCE = 7,
    H5T_ENUM = 8,
    H5T_VLEN = 9,
    H5T_ARRAY = 10,
    H5T_COMPLEX = 11, // New in HDF5 2.0
    H5T_NCLASSES = 12,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_order_t {
    H5T_ORDER_ERROR = -1,
    H5T_ORDER_LE = 0,
    H5T_ORDER_BE = 1,
    H5T_ORDER_VAX = 2,
    H5T_ORDER_MIXED = 3,
    H5T_ORDER_NONE = 4,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_sign_t {
    H5T_SGN_ERROR = -1,
    H5T_SGN_NONE = 0,
    H5T_SGN_2 = 1,
    H5T_NSGN = 2,
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum H5T_cset_t {
    H5T_CSET_ERROR = -1,
    #[default]
    H5T_CSET_ASCII = 0,
    H5T_CSET_UTF8 = 1,
}

pub const H5T_CSET_ASCII: H5T_cset_t = H5T_cset_t::H5T_CSET_ASCII;
pub const H5T_CSET_UTF8: H5T_cset_t = H5T_cset_t::H5T_CSET_UTF8;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_pad_t {
    H5T_PAD_ERROR = -1,
    H5T_PAD_ZERO = 0,
    H5T_PAD_ONE = 1,
    H5T_PAD_BACKGROUND = 2,
    H5T_NPAD = 3,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_str_t {
    H5T_STR_ERROR = -1,
    H5T_STR_NULLTERM = 0,
    H5T_STR_NULLPAD = 1,
    H5T_STR_SPACEPAD = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_norm_t {
    H5T_NORM_ERROR = -1,
    H5T_NORM_IMPLIED = 0,
    H5T_NORM_MSBSET = 1,
    H5T_NORM_NONE = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_cmd_t {
    H5T_CONV_INIT = 0,
    H5T_CONV_CONV = 1,
    H5T_CONV_FREE = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_bkg_t {
    H5T_BKG_NO = 0,
    H5T_BKG_TEMP = 1,
    H5T_BKG_YES = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5T_cdata_t {
    pub command: H5T_cmd_t,
    pub need_bkg: H5T_bkg_t,
    pub recalc: hbool_t,
    pub priv_: *mut c_void,
}

impl Default for H5T_cdata_t {
    fn default() -> Self {
        Self {
            command: H5T_cmd_t::H5T_CONV_INIT,
            need_bkg: H5T_bkg_t::H5T_BKG_NO,
            recalc: 0,
            priv_: std::ptr::null_mut(),
        }
    }
}

pub type H5T_conv_t = Option<
    unsafe extern "C" fn(
        src_id: hid_t,
        dst_id: hid_t,
        cdata: *mut H5T_cdata_t,
        nelmts: size_t,
        buf_stride: size_t,
        bkg_stride: size_t,
        buf: *mut c_void,
        bkg: *mut c_void,
        dxpl: hid_t,
    ) -> herr_t,
>;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_conv_except_t {
    H5T_CONV_EXCEPT_RANGE_HI = 0,
    H5T_CONV_EXCEPT_RANGE_LOW = 1,
    H5T_CONV_EXCEPT_PRECISION = 2,
    H5T_CONV_EXCEPT_TRUNCATE = 3,
    H5T_CONV_EXCEPT_PINF = 4,
    H5T_CONV_EXCEPT_NINF = 5,
    H5T_CONV_EXCEPT_NAN = 6,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5T_conv_ret_t {
    H5T_CONV_ABORT = -1,
    H5T_CONV_UNHANDLED = 0,
    H5T_CONV_HANDLED = 1,
}

pub type H5T_conv_except_func_t = Option<
    extern "C" fn(
        except_type: H5T_conv_except_t,
        src_id: hid_t,
        dst_id: hid_t,
        src_buf: *mut c_void,
        dst_buf: *mut c_void,
        user_data: *mut c_void,
    ) -> H5T_conv_ret_t,
>;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5S_class_t {
    H5S_NO_CLASS = -1,
    H5S_SCALAR = 0,
    H5S_SIMPLE = 1,
    H5S_NULL = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5S_seloper_t {
    H5S_SELECT_NOOP = -1,
    H5S_SELECT_SET = 0,
    H5S_SELECT_OR = 1,
    H5S_SELECT_AND = 2,
    H5S_SELECT_XOR = 3,
    H5S_SELECT_NOTB = 4,
    H5S_SELECT_NOTA = 5,
    H5S_SELECT_APPEND = 6,
    H5S_SELECT_PREPEND = 7,
    H5S_SELECT_INVALID = 8,
}

pub const H5S_SELECT_SET: H5S_seloper_t = H5S_seloper_t::H5S_SELECT_SET;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5S_sel_type {
    H5S_SEL_ERROR = -1,
    H5S_SEL_NONE = 0,
    H5S_SEL_POINTS = 1,
    H5S_SEL_HYPERSLABS = 2,
    H5S_SEL_ALL = 3,
    H5S_SEL_N = 4,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5D_layout_t {
    H5D_LAYOUT_ERROR = -1,
    H5D_COMPACT = 0,
    H5D_CONTIGUOUS = 1,
    H5D_CHUNKED = 2,
    H5D_VIRTUAL = 3,
    H5D_NLAYOUTS = 4,
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum H5D_alloc_time_t {
    H5D_ALLOC_TIME_ERROR = -1,
    #[default]
    H5D_ALLOC_TIME_DEFAULT = 0,
    H5D_ALLOC_TIME_EARLY = 1,
    H5D_ALLOC_TIME_LATE = 2,
    H5D_ALLOC_TIME_INCR = 3,
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum H5D_fill_time_t {
    H5D_FILL_TIME_ERROR = -1,
    #[default]
    H5D_FILL_TIME_ALLOC = 0,
    H5D_FILL_TIME_NEVER = 1,
    H5D_FILL_TIME_IFSET = 2,
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum H5D_fill_value_t {
    H5D_FILL_VALUE_ERROR = -1,
    #[default]
    H5D_FILL_VALUE_UNDEFINED = 0,
    H5D_FILL_VALUE_DEFAULT = 1,
    H5D_FILL_VALUE_USER_DEFINED = 2,
}

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum H5F_close_degree_t {
    #[default]
    H5F_CLOSE_DEFAULT = 0,
    H5F_CLOSE_WEAK = 1,
    H5F_CLOSE_SEMI = 2,
    H5F_CLOSE_STRONG = 3,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum H5F_libver_t {
    H5F_LIBVER_ERROR = -1,
    #[default]
    H5F_LIBVER_EARLIEST = 0,
    H5F_LIBVER_V18 = 1,
    H5F_LIBVER_V110 = 2,
    H5F_LIBVER_V112 = 3,
    H5F_LIBVER_V114 = 4,
    H5F_LIBVER_NBOUNDS = 5,
}

pub const H5F_LIBVER_LATEST: H5F_libver_t = H5F_libver_t::H5F_LIBVER_V114;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5F_mem_t {
    H5FD_MEM_NOLIST = -1,
    H5FD_MEM_DEFAULT = 0,
    H5FD_MEM_SUPER = 1,
    H5FD_MEM_BTREE = 2,
    H5FD_MEM_DRAW = 3,
    H5FD_MEM_GHEAP = 4,
    H5FD_MEM_LHEAP = 5,
    H5FD_MEM_OHDR = 6,
    H5FD_MEM_NTYPES = 7,
}

pub const H5FD_MEM_NTYPES: usize = 7;

/// MPI-I/O dataset transfer mode (`H5FD_mpio_xfer_t`).
#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum H5FD_mpio_xfer_t {
    /// Independent dataset transfer (`H5FD_MPIO_INDEPENDENT`).
    #[default]
    H5FD_MPIO_INDEPENDENT = 0,
    /// Collective dataset transfer (`H5FD_MPIO_COLLECTIVE`).
    H5FD_MPIO_COLLECTIVE = 1,
}

pub const H5FD_MPIO_INDEPENDENT: H5FD_mpio_xfer_t = H5FD_mpio_xfer_t::H5FD_MPIO_INDEPENDENT;
pub const H5FD_MPIO_COLLECTIVE: H5FD_mpio_xfer_t = H5FD_mpio_xfer_t::H5FD_MPIO_COLLECTIVE;

/// How HDF5 actually did a dataset transfer (`H5D_mpio_actual_io_mode_t`, HDF5 1.8.8+).
#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, PartialOrd)]
pub enum H5D_mpio_actual_io_mode_t {
    /// The transfer was not collective.
    #[default]
    H5D_MPIO_NO_COLLECTIVE = 0,
    /// A chunked dataset was transferred independently by each rank.
    H5D_MPIO_CHUNK_INDEPENDENT = 1,
    /// A chunked dataset was transferred collectively.
    H5D_MPIO_CHUNK_COLLECTIVE = 2,
    /// A chunked dataset was transferred with a mix of independent and collective I/O.
    H5D_MPIO_CHUNK_MIXED = 3,
    /// A contiguous dataset was transferred collectively.
    H5D_MPIO_CONTIGUOUS_COLLECTIVE = 4,
}

/// Why a dataset transfer was not collective (`H5D_mpio_no_collective_cause_t`, HDF5 1.8.8+).
///
/// The variants are separate bits, so the values returned by
/// `H5Pget_mpio_no_collective_cause` are combinations of them.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd)]
pub enum H5D_mpio_no_collective_cause_t {
    /// The transfer was collective.
    H5D_MPIO_COLLECTIVE = 0x00,
    /// The dataset transfer property list asked for independent I/O.
    H5D_MPIO_SET_INDEPENDENT = 0x01,
    /// The transfer needed a datatype conversion.
    H5D_MPIO_DATATYPE_CONVERSION = 0x02,
    /// The transfer needed a data transform.
    H5D_MPIO_DATA_TRANSFORMS = 0x04,
    /// The library was built without MPI optimized types.
    H5D_MPIO_MPI_OPT_TYPES_ENV_VAR_DISABLED = 0x08,
    /// The dataspaces were neither simple nor scalar.
    H5D_MPIO_NOT_SIMPLE_OR_SCALAR_DATASPACES = 0x10,
    /// The dataset was neither contiguous nor chunked.
    H5D_MPIO_NOT_CONTIGUOUS_OR_CHUNKED_DATASET = 0x20,
    /// Parallel filtered writes are disabled.
    H5D_MPIO_PARALLEL_FILTERED_WRITES_DISABLED = 0x40,
    /// HDF5 hit an error while checking whether the transfer could be collective.
    H5D_MPIO_ERROR_WHILE_CHECKING_COLLECTIVE_POSSIBLE = 0x80,
    /// The transfer had no selection to do I/O on.
    H5D_MPIO_NO_SELECTION_IO = 0x100,
    /// Sentinel; not a cause.
    H5D_MPIO_NO_COLLECTIVE_MAX_CAUSE = 0x200,
}

// H5FD log flags
pub const H5FD_LOG_LOC_READ: u64 = 0x0001;
pub const H5FD_LOG_LOC_WRITE: u64 = 0x0002;
pub const H5FD_LOG_LOC_SEEK: u64 = 0x0004;
pub const H5FD_LOG_LOC_IO: u64 = H5FD_LOG_LOC_READ | H5FD_LOG_LOC_WRITE | H5FD_LOG_LOC_SEEK;
pub const H5FD_LOG_FILE_READ: u64 = 0x0008;
pub const H5FD_LOG_FILE_WRITE: u64 = 0x0010;
pub const H5FD_LOG_FILE_IO: u64 = H5FD_LOG_FILE_READ | H5FD_LOG_FILE_WRITE;
pub const H5FD_LOG_FLAVOR: u64 = 0x0020;
pub const H5FD_LOG_NUM_READ: u64 = 0x0040;
pub const H5FD_LOG_NUM_WRITE: u64 = 0x0080;
pub const H5FD_LOG_NUM_SEEK: u64 = 0x0100;
pub const H5FD_LOG_NUM_TRUNCATE: u64 = 0x0200;
pub const H5FD_LOG_NUM_IO: u64 =
    H5FD_LOG_NUM_READ | H5FD_LOG_NUM_WRITE | H5FD_LOG_NUM_SEEK | H5FD_LOG_NUM_TRUNCATE;
pub const H5FD_LOG_TIME_OPEN: u64 = 0x0400;
pub const H5FD_LOG_TIME_STAT: u64 = 0x0800;
pub const H5FD_LOG_TIME_READ: u64 = 0x1000;
pub const H5FD_LOG_TIME_WRITE: u64 = 0x2000;
pub const H5FD_LOG_TIME_SEEK: u64 = 0x4000;
pub const H5FD_LOG_TIME_TRUNCATE: u64 = 0x8000;
pub const H5FD_LOG_TIME_CLOSE: u64 = 0x10000;
pub const H5FD_LOG_TIME_IO: u64 = H5FD_LOG_TIME_OPEN
    | H5FD_LOG_TIME_STAT
    | H5FD_LOG_TIME_READ
    | H5FD_LOG_TIME_WRITE
    | H5FD_LOG_TIME_SEEK
    | H5FD_LOG_TIME_TRUNCATE
    | H5FD_LOG_TIME_CLOSE;
pub const H5FD_LOG_ALLOC: u64 = 0x20000;
pub const H5FD_LOG_FREE: u64 = 0x40000;
pub const H5FD_LOG_TRUNCATE: u64 = H5FD_LOG_NUM_TRUNCATE | H5FD_LOG_TIME_TRUNCATE;
pub const H5FD_LOG_META_IO: u64 = H5FD_LOG_ALLOC | H5FD_LOG_FREE;
pub const H5FD_LOG_ALL: u64 = H5FD_LOG_LOC_IO
    | H5FD_LOG_FILE_IO
    | H5FD_LOG_FLAVOR
    | H5FD_LOG_NUM_IO
    | H5FD_LOG_TIME_IO
    | H5FD_LOG_META_IO;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum H5F_fspace_strategy_t {
    #[default]
    H5F_FSPACE_STRATEGY_FSM_AGGR = 0,
    H5F_FSPACE_STRATEGY_PAGE = 1,
    H5F_FSPACE_STRATEGY_AGGR = 2,
    H5F_FSPACE_STRATEGY_NONE = 3,
    H5F_FSPACE_STRATEGY_NTYPES = 4,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5O_type_t {
    H5O_TYPE_UNKNOWN = -1,
    H5O_TYPE_GROUP = 0,
    H5O_TYPE_DATASET = 1,
    H5O_TYPE_NAMED_DATATYPE = 2,
    H5O_TYPE_MAP = 3,
    H5O_TYPE_NTYPES = 4,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5R_type_t {
    H5R_BADTYPE = -1,
    H5R_OBJECT1 = 0,
    H5R_DATASET_REGION1 = 1,
    H5R_OBJECT2 = 2,
    H5R_DATASET_REGION2 = 3,
    H5R_ATTR = 4,
    H5R_MAXTYPE = 5,
}

pub const H5R_OBJECT: H5R_type_t = H5R_type_t::H5R_OBJECT1;
pub const H5R_OBJECT1: H5R_type_t = H5R_type_t::H5R_OBJECT1;
pub const H5R_OBJECT2: H5R_type_t = H5R_type_t::H5R_OBJECT2;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5L_type_t {
    H5L_TYPE_ERROR = -1,
    H5L_TYPE_HARD = 0,
    H5L_TYPE_SOFT = 1,
    H5L_TYPE_EXTERNAL = 64,
    H5L_TYPE_MAX = 255,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5_iter_order_t {
    H5_ITER_UNKNOWN = -1,
    H5_ITER_INC = 0,
    H5_ITER_DEC = 1,
    H5_ITER_NATIVE = 2,
    H5_ITER_N = 3,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5_index_t {
    H5_INDEX_UNKNOWN = -1,
    H5_INDEX_NAME = 0,
    H5_INDEX_CRT_ORDER = 1,
    H5_INDEX_N = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5C_cache_incr_mode {
    H5C_incr__off = 0,
    H5C_incr__threshold = 1,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5C_cache_decr_mode {
    H5C_decr__off = 0,
    H5C_decr__threshold = 1,
    H5C_decr__age_out = 2,
    H5C_decr__age_out_with_threshold = 3,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5C_cache_flash_incr_mode {
    H5C_flash_incr__off = 0,
    H5C_flash_incr__add_space = 1,
}

// =============================================================================
// Filter/compression constants
// =============================================================================

pub type H5Z_filter_t = c_int;

pub const H5Z_FILTER_ERROR: H5Z_filter_t = -1;
pub const H5Z_FILTER_NONE: H5Z_filter_t = 0;
pub const H5Z_FILTER_DEFLATE: H5Z_filter_t = 1;
pub const H5Z_FILTER_SHUFFLE: H5Z_filter_t = 2;
pub const H5Z_FILTER_FLETCHER32: H5Z_filter_t = 3;
pub const H5Z_FILTER_SZIP: H5Z_filter_t = 4;
pub const H5Z_FILTER_NBIT: H5Z_filter_t = 5;
pub const H5Z_FILTER_SCALEOFFSET: H5Z_filter_t = 6;

pub const H5Z_FLAG_OPTIONAL: c_uint = 0x0001;
pub const H5Z_FLAG_MANDATORY: c_uint = 0x0000;
pub const H5Z_FLAG_REVERSE: c_uint = 0x0100;
pub const H5Z_CLASS_T_VERS: c_int = 1;

pub const H5Z_FILTER_CONFIG_ENCODE_ENABLED: c_uint = 0x0001;
pub const H5Z_FILTER_CONFIG_DECODE_ENABLED: c_uint = 0x0002;

pub const H5Z_SO_INT: c_int = 1;
pub const H5Z_SO_FLOAT_DSCALE: c_int = 0;

pub const H5_SZIP_EC_OPTION_MASK: c_uint = 4;
pub const H5_SZIP_NN_OPTION_MASK: c_uint = 32;
pub const H5_SZIP_MAX_PIXELS_PER_BLOCK: c_uint = 32;

// =============================================================================
// Structs
// =============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5O_info2_t {
    pub fileno: c_ulong,
    pub token: H5O_token_t,
    pub type_: H5O_type_t,
    pub rc: c_uint,
    pub atime: i64,
    pub mtime: i64,
    pub ctime: i64,
    pub btime: i64,
    pub num_attrs: hsize_t,
}

/// Index/heap info structure for HDF5 < 1.12
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct H5_ih_info_t {
    pub index_size: hsize_t,
    pub heap_size: hsize_t,
}

/// Object header info structure for HDF5 < 1.12
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct H5O_hdr_info_t {
    pub version: c_uint,
    pub nmesgs: c_uint,
    pub nchunks: c_uint,
    pub flags: c_uint,
    pub space: H5O_hdr_info_space_t,
    pub mesg: H5O_hdr_info_mesg_t,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct H5O_hdr_info_space_t {
    pub total: hsize_t,
    pub meta: hsize_t,
    pub mesg: hsize_t,
    pub free: hsize_t,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct H5O_hdr_info_mesg_t {
    pub present: u64,
    pub shared: u64,
}

/// Meta size info structure for HDF5 < 1.12
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct H5O_meta_size_t {
    pub obj: H5_ih_info_t,
    pub attr: H5_ih_info_t,
}

/// Object info structure for HDF5 < 1.12 (uses haddr_t instead of token)
/// This must match the full H5O_info_t structure in HDF5 1.10.x
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5O_info1_t {
    pub fileno: c_ulong,
    pub addr: haddr_t,
    pub type_: H5O_type_t,
    pub rc: c_uint,
    pub atime: i64,
    pub mtime: i64,
    pub ctime: i64,
    pub btime: i64,
    pub num_attrs: hsize_t,
    pub hdr: H5O_hdr_info_t,
    pub meta_size: H5O_meta_size_t,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct H5O_token_t {
    pub __data: [u8; 16],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5L_info2_t {
    pub type_: H5L_type_t,
    pub corder_valid: hbool_t,
    pub corder: i64,
    pub cset: H5T_cset_t,
    pub u: H5L_info2_t_u,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union H5L_info2_t_u {
    pub token: H5O_token_t,
    pub val_size: size_t,
}

impl std::fmt::Debug for H5L_info2_t_u {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H5L_info2_t_u").finish()
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5A_info_t {
    pub corder_valid: hbool_t,
    pub corder: c_uint,
    pub cset: H5T_cset_t,
    pub data_size: hsize_t,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5E_error2_t {
    pub cls_id: hid_t,
    pub maj_num: hid_t,
    pub min_num: hid_t,
    pub line: c_uint,
    pub func_name: *const c_char,
    pub file_name: *const c_char,
    pub desc: *const c_char,
}

/// Legacy object reference type (v1.8-1.10)
pub type hobj_ref_t = haddr_t;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5R_ref_t {
    pub u: H5R_ref_t_u,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union H5R_ref_t_u {
    pub __data: [u8; 64],
    pub align: u64,
}

impl std::fmt::Debug for H5R_ref_t_u {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H5R_ref_t_u").finish()
    }
}

#[repr(C)]
pub struct H5Z_class2_t {
    pub version: c_int,
    pub id: H5Z_filter_t,
    pub encoder_present: c_uint,
    pub decoder_present: c_uint,
    pub name: *const c_char,
    pub can_apply: Option<unsafe extern "C" fn(hid_t, hid_t, hid_t) -> htri_t>,
    pub set_local: Option<unsafe extern "C" fn(hid_t, hid_t, hid_t) -> herr_t>,
    pub filter: Option<
        unsafe extern "C" fn(
            c_uint,
            size_t,
            *const c_uint,
            size_t,
            *mut size_t,
            *mut *mut c_void,
        ) -> size_t,
    >,
}

// H5AC cache config constants
pub const H5AC__CURR_CACHE_CONFIG_VERSION: c_int = 1;
pub const H5AC__MAX_TRACE_FILE_NAME_LEN: usize = 1024;
pub const H5AC_METADATA_WRITE_STRATEGY__PROCESS_0_ONLY: c_int = 0;
pub const H5AC_METADATA_WRITE_STRATEGY__DISTRIBUTED: c_int = 1;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5AC_cache_config_t {
    pub version: c_int,
    pub rpt_fcn_enabled: hbool_t,
    pub open_trace_file: hbool_t,
    pub close_trace_file: hbool_t,
    pub trace_file_name: [c_char; H5AC__MAX_TRACE_FILE_NAME_LEN + 1],
    pub evictions_enabled: hbool_t,
    pub set_initial_size: hbool_t,
    pub initial_size: size_t,
    pub min_clean_fraction: c_double,
    pub max_size: size_t,
    pub min_size: size_t,
    pub epoch_length: c_long,
    pub incr_mode: H5C_cache_incr_mode,
    pub lower_hr_threshold: c_double,
    pub increment: c_double,
    pub apply_max_increment: hbool_t,
    pub max_increment: size_t,
    pub flash_incr_mode: H5C_cache_flash_incr_mode,
    pub flash_multiple: c_double,
    pub flash_threshold: c_double,
    pub decr_mode: H5C_cache_decr_mode,
    pub upper_hr_threshold: c_double,
    pub decrement: c_double,
    pub apply_max_decrement: hbool_t,
    pub max_decrement: size_t,
    pub epochs_before_eviction: c_int,
    pub apply_empty_reserve: hbool_t,
    pub empty_reserve: c_double,
    pub dirty_bytes_threshold: size_t,
    pub metadata_write_strategy: c_int,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5AC_cache_image_config_t {
    pub version: c_int,
    pub generate_image: hbool_t,
    pub save_resize_status: hbool_t,
    pub entry_ageout: c_int,
}

pub const H5AC__CACHE_IMAGE__ENTRY_AGEOUT__NONE: c_int = -1;

// =============================================================================
// Additional structs
// =============================================================================

/// Alias for H5L_info2_t (v1 alias for compatibility)
pub type H5L_info_t = H5L_info2_t;

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum H5G_storage_type_t {
    H5G_STORAGE_TYPE_UNKNOWN = -1,
    H5G_STORAGE_TYPE_SYMBOL_TABLE = 0,
    H5G_STORAGE_TYPE_COMPACT = 1,
    H5G_STORAGE_TYPE_DENSE = 2,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct H5G_info_t {
    pub storage_type: H5G_storage_type_t,
    pub nlinks: hsize_t,
    pub max_corder: i64,
    pub mounted: hbool_t,
}

impl Default for H5G_info_t {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

// =============================================================================
// Callback types
// =============================================================================

/// Error auto-callback type
pub type H5E_auto2_t = Option<unsafe extern "C" fn(hid_t, *mut c_void) -> herr_t>;

/// Attribute iteration operator (v2)
pub type H5A_operator2_t =
    Option<unsafe extern "C" fn(hid_t, *const c_char, *const H5A_info_t, *mut c_void) -> herr_t>;

/// Link iteration operator (v2)
pub type H5L_iterate2_t =
    Option<unsafe extern "C" fn(hid_t, *const c_char, *const H5L_info2_t, *mut c_void) -> herr_t>;

/// Alias for H5L_iterate2_t (compatibility)
pub type H5L_iterate_t = H5L_iterate2_t;

// =============================================================================
// Version info
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    pub major: u8,
    pub minor: u8,
    pub micro: u8,
}

pub const HDF5_VERSION: Version = Version { major: 1, minor: 14, micro: 0 };

// =============================================================================
// MPI handle ABI and runtime capability types
// =============================================================================

/// C ABI representation of `MPI_Comm` and `MPI_Info` handles.
///
/// Parallel `libhdf5` is compiled against a specific MPI implementation's headers:
/// - Open MPI defines `MPI_Comm` and `MPI_Info` as opaque pointers (`*mut c_void`).
/// - MPICH and ABI-compatible derivatives (Intel MPI, MVAPICH, Cray MPICH) define them as `c_int`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MpiHandleAbi {
    /// Pointer-sized MPI handles (`*mut c_void`), as used by Open MPI.
    Pointer,
    /// `c_int`-sized MPI handles, as used by MPICH and derivatives.
    Int,
}

/// MPI implementation family used to match the runtime-loaded parallel `libhdf5`
/// with the in-process `libmpi` instance and C handle ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MpiFamily {
    /// Open MPI (pointer handle ABI; Debian/Ubuntu `libhdf5_openmpi.so`).
    OpenMpi,
    /// MPICH and ABI-compatible derivatives (`c_int` handle ABI; Debian/Ubuntu `libhdf5_mpich.so`).
    Mpich,
}

impl MpiFamily {
    /// Returns the C handle ABI used by this MPI family.
    pub const fn handle_abi(self) -> MpiHandleAbi {
        match self {
            Self::OpenMpi => MpiHandleAbi::Pointer,
            Self::Mpich => MpiHandleAbi::Int,
        }
    }
}

impl fmt::Display for MpiFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenMpi => f.write_str("Open MPI"),
            Self::Mpich => f.write_str("MPICH"),
        }
    }
}

/// A borrowed raw `MPI_Comm` handle carrying its C ABI representation.
///
/// `hdf5-rt` never duplicates, frees, or calls MPI on this value during `Clone`,
/// `Debug`, or `Drop`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RawMpiComm {
    /// Pointer-sized `MPI_Comm` (e.g. Open MPI `*mut ompi_communicator_t`).
    Pointer(*mut c_void),
    /// `c_int`-sized `MPI_Comm` (e.g. MPICH `int`).
    Int(c_int),
}

impl RawMpiComm {
    /// Returns the C handle ABI of this communicator handle.
    pub const fn abi(self) -> MpiHandleAbi {
        match self {
            Self::Pointer(_) => MpiHandleAbi::Pointer,
            Self::Int(_) => MpiHandleAbi::Int,
        }
    }
}

impl fmt::Debug for RawMpiComm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pointer(p) => f.debug_tuple("RawMpiComm::Pointer").field(p).finish(),
            Self::Int(v) => f.debug_tuple("RawMpiComm::Int").field(v).finish(),
        }
    }
}

impl<T> From<*mut T> for RawMpiComm {
    fn from(ptr: *mut T) -> Self {
        Self::Pointer(ptr.cast())
    }
}

impl From<c_int> for RawMpiComm {
    fn from(val: c_int) -> Self {
        Self::Int(val)
    }
}

/// A borrowed raw `MPI_Info` handle carrying its C ABI representation.
///
/// May represent either a valid `MPI_Info` or the active MPI implementation's
/// `MPI_INFO_NULL` (note that `MPI_INFO_NULL` is non-zero on Open MPI).
/// `hdf5-rt` never assumes `0` means `MPI_INFO_NULL` and never duplicates or frees
/// borrowed handles.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RawMpiInfo {
    /// Pointer-sized `MPI_Info` (e.g. Open MPI `*mut ompi_info_t`).
    Pointer(*mut c_void),
    /// `c_int`-sized `MPI_Info` (e.g. MPICH `int`).
    Int(c_int),
}

impl RawMpiInfo {
    /// Returns the C handle ABI of this info handle.
    pub const fn abi(self) -> MpiHandleAbi {
        match self {
            Self::Pointer(_) => MpiHandleAbi::Pointer,
            Self::Int(_) => MpiHandleAbi::Int,
        }
    }
}

impl fmt::Debug for RawMpiInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pointer(p) => f.debug_tuple("RawMpiInfo::Pointer").field(p).finish(),
            Self::Int(v) => f.debug_tuple("RawMpiInfo::Int").field(v).finish(),
        }
    }
}

impl<T> From<*mut T> for RawMpiInfo {
    fn from(ptr: *mut T) -> Self {
        Self::Pointer(ptr.cast())
    }
}

impl From<c_int> for RawMpiInfo {
    fn from(val: c_int) -> Self {
        Self::Int(val)
    }
}

/// Version-dependent symbol used to resolve the MPIO virtual file driver ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MpioDriverIdSymbol {
    /// HDF5 1.x: resolved via `hid_t H5FD_mpio_init(void)`.
    H5fdMpioInit,
    /// HDF5 2.x: resolved via global variable `hid_t H5FD_MPIO_id_g`.
    H5fdMpioIdGlobal,
}

/// Reason why a loaded HDF5 library does not provide MPIO support.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MpioUnavailableReason {
    /// The HDF5 major version is not supported for MPIO driver-ID resolution.
    UnsupportedHdf5Major { version: Version },
    /// One or more required MPIO symbols were missing from the library.
    MissingSymbols { missing: Vec<&'static str> },
}

impl fmt::Display for MpioUnavailableReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedHdf5Major { version } => write!(
                f,
                "MPIO is not supported on HDF5 {}.{}.{} (unsupported major version {})",
                version.major, version.minor, version.micro, version.major
            ),
            Self::MissingSymbols { missing } => {
                write!(f, "missing required MPIO symbols: {}", missing.join(", "))
            }
        }
    }
}

/// MPIO capability status of the runtime-loaded HDF5 library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MpioCapability {
    /// Parallel HDF5 with verified MPIO entry points and driver-ID symbol.
    Available {
        /// Driver-ID symbol resolution strategy selected for this HDF5 major version.
        driver_id_symbol: MpioDriverIdSymbol,
        /// Detected MPI implementation family, if identifiable from symbols or library path.
        mpi_family: Option<MpiFamily>,
    },
    /// Serial HDF5 or a build lacking verified MPIO support.
    Unavailable(MpioUnavailableReason),
}

impl MpioCapability {
    /// Returns `true` if MPIO support was verified on the latched library.
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    /// Returns the detected MPI family if MPIO is available and the family was identified.
    pub const fn mpi_family(&self) -> Option<MpiFamily> {
        match self {
            Self::Available { mpi_family, .. } => *mpi_family,
            Self::Unavailable(_) => None,
        }
    }
}

/// Metadata and capability snapshot for the latched runtime-loaded HDF5 library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryInfo {
    /// Library path or SONAME that was loaded.
    pub path: String,
    /// Runtime version reported by `H5get_libversion`.
    pub version: Version,
    /// Verified MPIO capability state.
    pub mpio: MpioCapability,
}

/// Configuration for pre-latch runtime HDF5 library discovery and validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryInitOptions {
    /// Explicit candidate library paths/SONAMEs to try in order.
    pub candidates: Vec<String>,
    /// Whether to search default platform candidate paths after `candidates`.
    pub search_defaults: bool,
    /// Require verified parallel MPIO support; never fall back to serial `libhdf5`.
    pub require_mpio: bool,
    /// Optional expected MPI family to enforce in-process `libmpi` compatibility.
    pub mpi_family: Option<MpiFamily>,
}

impl Default for LibraryInitOptions {
    fn default() -> Self {
        Self {
            candidates: Vec::new(),
            search_defaults: true,
            require_mpio: false,
            mpi_family: None,
        }
    }
}

impl LibraryInitOptions {
    /// Creates default initialization options (searches default platform paths, MPIO optional).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates initialization options requiring MPIO support (never falls back to serial).
    pub fn require_mpio() -> Self {
        Self { require_mpio: true, ..Self::default() }
    }

    /// Sets a single explicit candidate path and disables fallback to default platform paths.
    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.candidates = vec![path.into()];
        self.search_defaults = false;
        self
    }

    /// Sets explicit candidate paths to try before (or instead of) default platform paths.
    pub fn with_candidates<I, S>(mut self, candidates: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.candidates = candidates.into_iter().map(Into::into).collect();
        self
    }

    /// Controls whether default platform library paths are searched after explicit candidates.
    pub const fn search_defaults(mut self, search_defaults: bool) -> Self {
        self.search_defaults = search_defaults;
        self
    }

    /// Sets whether verified MPIO support is required.
    pub const fn with_require_mpio(mut self, require_mpio: bool) -> Self {
        self.require_mpio = require_mpio;
        self
    }

    /// Constrains candidate discovery to a specific MPI implementation family.
    pub const fn with_mpi_family(mut self, family: MpiFamily) -> Self {
        self.mpi_family = Some(family);
        self
    }
}

/// Reason why a single candidate library was rejected during handle-free probing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CandidateRejection {
    /// `dlopen` / `Library::new` failed.
    LoadFailed(String),
    /// A core HDF5 symbol (such as `H5get_libversion` or `H5open`) was missing.
    MissingCoreSymbol(&'static str),
    /// `H5get_libversion` returned a negative error code.
    VersionQueryFailed(herr_t),
    /// HDF5 version is older than the minimum supported version (1.10.4).
    UnsupportedHdf5Version(Version),
    /// HDF5 major version is not supported for MPIO.
    UnsupportedHdf5MajorForMpio(Version),
    /// Candidate lacked one or more required MPIO symbols.
    MissingMpioSymbols(Vec<&'static str>),
    /// Candidate's detected MPI family conflicted with the expected/in-process MPI family.
    MpiFamilyMismatch { expected: MpiFamily, found: MpiFamily },
}

impl fmt::Display for CandidateRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LoadFailed(err) => write!(f, "dlopen failed: {err}"),
            Self::MissingCoreSymbol(sym) => write!(f, "missing core symbol {sym}"),
            Self::VersionQueryFailed(code) => write!(f, "H5get_libversion failed (code {code})"),
            Self::UnsupportedHdf5Version(v) => write!(
                f,
                "HDF5 {}.{}.{} is below minimum supported version 1.10.4",
                v.major, v.minor, v.micro
            ),
            Self::UnsupportedHdf5MajorForMpio(v) => write!(
                f,
                "MPIO is not supported on HDF5 {}.{}.{} (unsupported major version {})",
                v.major, v.minor, v.micro, v.major
            ),
            Self::MissingMpioSymbols(syms) => {
                write!(f, "missing required MPIO symbols: {}", syms.join(", "))
            }
            Self::MpiFamilyMismatch { expected, found } => {
                write!(f, "MPI family mismatch: expected {expected}, candidate uses {found}")
            }
        }
    }
}

/// Diagnostic record for one probed candidate library path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateAttempt {
    /// Candidate path or SONAME that was probed.
    pub path: String,
    /// Why this candidate was rejected.
    pub reason: CandidateRejection,
}

/// Typed error returned by runtime library initialization and MPIO capability checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LibraryInitError {
    /// The HDF5 runtime library has not been initialized yet.
    NotInitialized,
    /// A library without MPIO support was already latched before MPIO was required.
    AlreadyLatchedWithoutMpio {
        /// Path/SONAME of the already-latched library.
        loaded_path: String,
        /// Version of the already-latched library.
        version: Version,
        /// Why the latched library does not support MPIO.
        reason: MpioUnavailableReason,
    },
    /// A parallel library was already latched with a conflicting MPI family.
    AlreadyLatchedMpiFamilyMismatch {
        /// Path/SONAME of the already-latched library.
        loaded_path: String,
        /// Expected MPI family requested by the caller.
        expected: MpiFamily,
        /// MPI family of the already-latched library.
        found: MpiFamily,
    },
    /// No candidate library satisfied the MPIO requirement (never falls back to serial).
    NoParallelLibraryFound {
        /// Diagnostic list of all probed candidates and their rejection reasons.
        attempts: Vec<CandidateAttempt>,
    },
    /// No candidate HDF5 library could be loaded and validated.
    LoadFailed {
        /// Diagnostic list of all probed candidates and their rejection reasons.
        attempts: Vec<CandidateAttempt>,
    },
    /// The MPIO driver ID symbol returned an invalid identifier.
    InvalidMpioDriverId(hid_t),
    /// `RawMpiComm` and `RawMpiInfo` had mismatched C handle ABIs (`Pointer` vs `Int`).
    MpiHandleAbiMismatch {
        /// ABI of the communicator handle.
        comm: MpiHandleAbi,
        /// ABI of the info handle.
        info: MpiHandleAbi,
    },
}

impl fmt::Display for LibraryInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInitialized => f.write_str("HDF5 runtime library is not initialized"),
            Self::AlreadyLatchedWithoutMpio { loaded_path, version, reason } => write!(
                f,
                "HDF5 library '{loaded_path}' (version {}.{}.{}) is already latched without MPIO support ({reason}); refusing to fall back to serial",
                version.major, version.minor, version.micro
            ),
            Self::AlreadyLatchedMpiFamilyMismatch { loaded_path, expected, found } => write!(
                f,
                "HDF5 library '{loaded_path}' is already latched with {found}, which conflicts with requested {expected}"
            ),
            Self::NoParallelLibraryFound { attempts } => {
                write!(f, "no compatible parallel (MPIO) HDF5 library found; tried {} candidate(s):", attempts.len())?;
                for attempt in attempts {
                    write!(f, "\n  - {}: {}", attempt.path, attempt.reason)?;
                }
                Ok(())
            }
            Self::LoadFailed { attempts } => {
                write!(f, "failed to load a compatible HDF5 library; tried {} candidate(s):", attempts.len())?;
                for attempt in attempts {
                    write!(f, "\n  - {}: {}", attempt.path, attempt.reason)?;
                }
                Ok(())
            }
            Self::InvalidMpioDriverId(id) => {
                write!(f, "resolved MPIO driver ID is invalid ({id})")
            }
            Self::MpiHandleAbiMismatch { comm, info } => write!(
                f,
                "MPI handle ABI mismatch: comm is {comm:?} while info is {info:?}"
            ),
        }
    }
}

impl std::error::Error for LibraryInitError {}

// =============================================================================
// Library management (atomic state publication)
// =============================================================================

struct MpioSymbols {
    set_fapl_mpio_ptr: unsafe extern "C" fn(hid_t, *mut c_void, *mut c_void) -> herr_t,
    set_fapl_mpio_int: unsafe extern "C" fn(hid_t, c_int, c_int) -> herr_t,
    get_fapl_mpio_ptr: unsafe extern "C" fn(hid_t, *mut *mut c_void, *mut *mut c_void) -> herr_t,
    get_fapl_mpio_int: unsafe extern "C" fn(hid_t, *mut c_int, *mut c_int) -> herr_t,
    set_dxpl_mpio: unsafe extern "C" fn(hid_t, H5FD_mpio_xfer_t) -> herr_t,
    get_dxpl_mpio: unsafe extern "C" fn(hid_t, *mut H5FD_mpio_xfer_t) -> herr_t,
    driver_id_symbol: MpioDriverIdSymbol,
    mpio_init_fn: Option<unsafe extern "C" fn() -> hid_t>,
    mpio_id_global: Option<*const hid_t>,
}

struct RuntimeState {
    library: &'static Library,
    path: String,
    version: Version,
    mpio: MpioCapability,
    mpio_symbols: Option<MpioSymbols>,
}

// SAFETY: All function pointers and `mpio_id_global` point into `library`, which is
// permanently leaked (`&'static Library`) for the lifetime of the process.
unsafe impl Send for RuntimeState {}
unsafe impl Sync for RuntimeState {}

impl RuntimeState {
    fn info(&self) -> LibraryInfo {
        LibraryInfo { path: self.path.clone(), version: self.version, mpio: self.mpio.clone() }
    }
}

static RUNTIME_STATE: OnceLock<RuntimeState> = OnceLock::new();
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// Thread-safety lock
pub static LOCK: ReentrantMutex<()> = ReentrantMutex::new(());

/// Get the library handle
fn get_library() -> &'static Library {
    RUNTIME_STATE
        .get()
        .expect("HDF5 library not initialized. Call hdf5::sys::init() first.")
        .library
}

/// Pure snapshot of a handle-free probe on a candidate `libhdf5` shared library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CandidateProbe {
    pub version: Version,
    pub has_set_fapl_mpio: bool,
    pub has_get_fapl_mpio: bool,
    pub has_set_dxpl_mpio: bool,
    pub has_get_dxpl_mpio: bool,
    pub has_mpio_init_fn: bool,
    pub has_mpio_id_global: bool,
    pub detected_mpi_family: Option<MpiFamily>,
}

/// Pure decision function for whether a probed candidate satisfies the caller's requirements.
pub(crate) fn evaluate_candidate_probe(
    probe: &CandidateProbe,
    require_mpio: bool,
    expected_mpi_family: Option<MpiFamily>,
) -> Result<MpioCapability, CandidateRejection> {
    if probe.version < (Version { major: 1, minor: 10, micro: 4 }) {
        return Err(CandidateRejection::UnsupportedHdf5Version(probe.version));
    }

    let mut missing = Vec::new();
    if !probe.has_set_fapl_mpio {
        missing.push("H5Pset_fapl_mpio");
    }
    if !probe.has_get_fapl_mpio {
        missing.push("H5Pget_fapl_mpio");
    }
    if !probe.has_set_dxpl_mpio {
        missing.push("H5Pset_dxpl_mpio");
    }
    if !probe.has_get_dxpl_mpio {
        missing.push("H5Pget_dxpl_mpio");
    }

    let driver_id_result = match probe.version.major {
        1 => {
            if probe.has_mpio_init_fn {
                Ok(MpioDriverIdSymbol::H5fdMpioInit)
            } else {
                missing.push("H5FD_mpio_init");
                Err(MpioUnavailableReason::MissingSymbols { missing: missing.clone() })
            }
        }
        2 => {
            if probe.has_mpio_id_global {
                Ok(MpioDriverIdSymbol::H5fdMpioIdGlobal)
            } else {
                missing.push("H5FD_MPIO_id_g");
                Err(MpioUnavailableReason::MissingSymbols { missing: missing.clone() })
            }
        }
        _ => Err(MpioUnavailableReason::UnsupportedHdf5Major { version: probe.version }),
    };

    let mpio_capability = match driver_id_result {
        Ok(driver_id_symbol) if missing.is_empty() => {
            MpioCapability::Available { driver_id_symbol, mpi_family: probe.detected_mpi_family }
        }
        Ok(_) => MpioCapability::Unavailable(MpioUnavailableReason::MissingSymbols { missing }),
        Err(reason) => MpioCapability::Unavailable(reason),
    };

    if require_mpio {
        match &mpio_capability {
            MpioCapability::Available { mpi_family, .. } => {
                if let (Some(expected), Some(found)) = (expected_mpi_family, *mpi_family) {
                    if expected != found {
                        return Err(CandidateRejection::MpiFamilyMismatch { expected, found });
                    }
                }
            }
            MpioCapability::Unavailable(MpioUnavailableReason::UnsupportedHdf5Major {
                version,
            }) => {
                return Err(CandidateRejection::UnsupportedHdf5MajorForMpio(*version));
            }
            MpioCapability::Unavailable(MpioUnavailableReason::MissingSymbols { missing }) => {
                return Err(CandidateRejection::MissingMpioSymbols(missing.clone()));
            }
        }
    }

    Ok(mpio_capability)
}

/// Pure decision function validating an already-latched library against requested options.
pub(crate) fn validate_latched_info(
    latched: &LibraryInfo,
    options: &LibraryInitOptions,
) -> Result<(), LibraryInitError> {
    if options.require_mpio {
        match &latched.mpio {
            MpioCapability::Available { mpi_family, .. } => {
                if let (Some(expected), Some(found)) = (options.mpi_family, *mpi_family) {
                    if expected != found {
                        return Err(LibraryInitError::AlreadyLatchedMpiFamilyMismatch {
                            loaded_path: latched.path.clone(),
                            expected,
                            found,
                        });
                    }
                }
            }
            MpioCapability::Unavailable(reason) => {
                return Err(LibraryInitError::AlreadyLatchedWithoutMpio {
                    loaded_path: latched.path.clone(),
                    version: latched.version,
                    reason: reason.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Heuristic MPI family detection from library filename/path.
pub(crate) fn detect_mpi_family_from_path(path: &str) -> Option<MpiFamily> {
    let lower = path.to_ascii_lowercase();
    if lower.contains("openmpi") || lower.contains("ompi") {
        Some(MpiFamily::OpenMpi)
    } else if lower.contains("mpich") || lower.contains("mvapich") || lower.contains("impi") {
        Some(MpiFamily::Mpich)
    } else {
        None
    }
}

/// Handle-free detection of an already-loaded in-process `libmpi` family via `RTLD_DEFAULT`.
#[cfg(unix)]
fn detect_in_process_mpi_family() -> Option<MpiFamily> {
    unsafe {
        let has_ompi = !libc::dlsym(libc::RTLD_DEFAULT, c"ompi_mpi_comm_world".as_ptr()).is_null();
        let has_mpich = !libc::dlsym(libc::RTLD_DEFAULT, c"MPIR_Version_string".as_ptr()).is_null()
            || !libc::dlsym(libc::RTLD_DEFAULT, c"MPID_Init".as_ptr()).is_null();
        match (has_ompi, has_mpich) {
            (true, false) => Some(MpiFamily::OpenMpi),
            (false, true) => Some(MpiFamily::Mpich),
            _ => None,
        }
    }
}

#[cfg(not(unix))]
fn detect_in_process_mpi_family() -> Option<MpiFamily> {
    None
}

fn has_non_null_symbol(lib: &Library, name: &[u8]) -> bool {
    unsafe { lib.get::<*const c_void>(name) }.is_ok_and(|sym| !(*sym).is_null())
}

/// Handle-free detection of a candidate `libhdf5`'s MPI family via its dynamic symbol table
/// (including `DT_NEEDED` dependencies) and filename.
fn detect_candidate_mpi_family(lib: &Library, path: &str) -> Option<MpiFamily> {
    let has_ompi = has_non_null_symbol(lib, b"ompi_mpi_comm_world");
    let has_mpich =
        has_non_null_symbol(lib, b"MPIR_Version_string") || has_non_null_symbol(lib, b"MPID_Init");
    match (has_ompi, has_mpich) {
        (true, false) => Some(MpiFamily::OpenMpi),
        (false, true) => Some(MpiFamily::Mpich),
        _ => detect_mpi_family_from_path(path),
    }
}

/// Returns the list of default library names/paths to try when loading HDF5.
///
/// The loader tries each candidate in order and stops at the first successful load.
/// Bare names (e.g. `"libhdf5.so"`) rely on the dynamic linker search path
/// (`LD_LIBRARY_PATH`, `/etc/ld.so.conf`, etc.), while absolute paths are tried directly.
fn default_library_candidates() -> Vec<&'static str> {
    #[cfg(target_os = "macos")]
    {
        vec![
            // Homebrew Apple Silicon (arm64)
            "/opt/homebrew/lib/libhdf5.dylib",
            "/opt/homebrew/opt/hdf5/lib/libhdf5.dylib",
            // Homebrew Intel (x86_64)
            "/usr/local/lib/libhdf5.dylib",
            "/usr/local/opt/hdf5/lib/libhdf5.dylib",
            // Bare name (system linker search)
            "libhdf5.dylib",
        ]
    }
    #[cfg(target_os = "linux")]
    {
        vec![
            // Bare names first (respects LD_LIBRARY_PATH and ld.so.conf)
            "libhdf5.so",
            "libhdf5_serial.so",
            // Debian/Ubuntu x86_64 serial
            "/usr/lib/x86_64-linux-gnu/hdf5/serial/libhdf5.so",
            // Debian/Ubuntu aarch64 serial
            "/usr/lib/aarch64-linux-gnu/hdf5/serial/libhdf5.so",
            // Fedora/RHEL/CentOS/openSUSE (x86_64 and aarch64 share /usr/lib64/)
            "/usr/lib64/libhdf5.so",
            // Arch Linux, Alpine, generic
            "/usr/lib/libhdf5.so",
            // Manual /usr/local installs
            "/usr/local/lib/libhdf5.so",
        ]
    }
    #[cfg(target_os = "windows")]
    {
        vec!["hdf5.dll"]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        vec!["libhdf5.so"]
    }
}

/// Returns the list of default candidate library paths when MPIO support is required.
///
/// Never includes known serial-only names (`libhdf5_serial.so`, `.../hdf5/serial/...`).
/// Includes Debian/Ubuntu `libhdf5_openmpi.so` / `libhdf5_mpich.so` paths ordered according
/// to the expected or detected [`MpiFamily`].
pub(crate) fn parallel_library_candidates(mpi_family: Option<MpiFamily>) -> Vec<&'static str> {
    #[cfg(target_os = "macos")]
    {
        let _ = mpi_family;
        vec![
            "/opt/homebrew/opt/hdf5-mpi/lib/libhdf5.dylib",
            "/opt/homebrew/lib/libhdf5.dylib",
            "/usr/local/opt/hdf5-mpi/lib/libhdf5.dylib",
            "/usr/local/lib/libhdf5.dylib",
            "libhdf5.dylib",
        ]
    }
    #[cfg(target_os = "linux")]
    {
        let mut out = vec!["libhdf5.so"];
        let openmpi_paths = [
            "libhdf5_openmpi.so",
            "/usr/lib/x86_64-linux-gnu/hdf5/openmpi/libhdf5.so",
            "/usr/lib/aarch64-linux-gnu/hdf5/openmpi/libhdf5.so",
            "/usr/lib/x86_64-linux-gnu/libhdf5_openmpi.so",
            "/usr/lib/aarch64-linux-gnu/libhdf5_openmpi.so",
            "/usr/lib64/openmpi/lib/libhdf5.so",
        ];
        let mpich_paths = [
            "libhdf5_mpich.so",
            "/usr/lib/x86_64-linux-gnu/hdf5/mpich/libhdf5.so",
            "/usr/lib/aarch64-linux-gnu/hdf5/mpich/libhdf5.so",
            "/usr/lib/x86_64-linux-gnu/libhdf5_mpich.so",
            "/usr/lib/aarch64-linux-gnu/libhdf5_mpich.so",
            "/usr/lib64/mpich/lib/libhdf5.so",
        ];
        match mpi_family {
            Some(MpiFamily::OpenMpi) => out.extend_from_slice(&openmpi_paths),
            Some(MpiFamily::Mpich) => out.extend_from_slice(&mpich_paths),
            None => {
                out.extend_from_slice(&openmpi_paths);
                out.extend_from_slice(&mpich_paths);
            }
        }
        out.extend_from_slice(&[
            "/usr/lib64/libhdf5.so",
            "/usr/lib/libhdf5.so",
            "/usr/local/lib/libhdf5.so",
        ]);
        out
    }
    #[cfg(target_os = "windows")]
    {
        let _ = mpi_family;
        vec!["hdf5.dll"]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = mpi_family;
        vec!["libhdf5.so"]
    }
}

fn build_candidate_list(
    options: &LibraryInitOptions,
    effective_family: Option<MpiFamily>,
) -> Vec<String> {
    let mut candidates = options.candidates.clone();
    if options.search_defaults {
        let defaults = if options.require_mpio {
            parallel_library_candidates(effective_family)
        } else {
            default_library_candidates()
        };
        for d in defaults {
            if !candidates.iter().any(|c| c == d) {
                candidates.push(d.to_string());
            }
        }
    }
    candidates
}

/// Handle-free probe of a loaded candidate `Library`.
///
/// Inspects required symbols via pure `dlsym` *before* calling any HDF5 C function so
/// serial libraries are rejected under `require_mpio` without executing any HDF5 code
/// (which could register `atexit(H5_term_library)` handlers that would SIGSEGV after
/// `dlclose`). Returns `(result, invoked_hdf5_code)` so callers never `dlclose` a library
/// whose C code was entered.
fn probe_candidate_library(
    lib: &Library,
    path: &str,
    require_mpio: bool,
    expected_mpi_family: Option<MpiFamily>,
) -> (Result<CandidateProbe, CandidateRejection>, bool) {
    let get_ver: Symbol<unsafe extern "C" fn(*mut c_uint, *mut c_uint, *mut c_uint) -> herr_t> =
        match unsafe { lib.get(b"H5get_libversion") } {
            Ok(sym) => sym,
            Err(_) => {
                return (Err(CandidateRejection::MissingCoreSymbol("H5get_libversion")), false)
            }
        };
    if unsafe { lib.get::<unsafe extern "C" fn() -> herr_t>(b"H5open") }.is_err() {
        return (Err(CandidateRejection::MissingCoreSymbol("H5open")), false);
    }

    let has_set_fapl_mpio = has_non_null_symbol(lib, b"H5Pset_fapl_mpio");
    let has_get_fapl_mpio = has_non_null_symbol(lib, b"H5Pget_fapl_mpio");
    let has_set_dxpl_mpio = has_non_null_symbol(lib, b"H5Pset_dxpl_mpio");
    let has_get_dxpl_mpio = has_non_null_symbol(lib, b"H5Pget_dxpl_mpio");
    let has_mpio_init_fn = has_non_null_symbol(lib, b"H5FD_mpio_init");
    let has_mpio_id_global = has_non_null_symbol(lib, b"H5FD_MPIO_id_g");
    let detected_mpi_family = detect_candidate_mpi_family(lib, path);

    // Pre-check MPIO symbols and MPI family via pure dlsym before calling H5get_libversion
    // so serial libraries can be cleanly rejected and dlclosed without ever running HDF5 code.
    if require_mpio {
        let mut missing = Vec::new();
        if !has_set_fapl_mpio {
            missing.push("H5Pset_fapl_mpio");
        }
        if !has_get_fapl_mpio {
            missing.push("H5Pget_fapl_mpio");
        }
        if !has_set_dxpl_mpio {
            missing.push("H5Pset_dxpl_mpio");
        }
        if !has_get_dxpl_mpio {
            missing.push("H5Pget_dxpl_mpio");
        }
        if !has_mpio_init_fn && !has_mpio_id_global {
            missing.push("H5FD_mpio_init / H5FD_MPIO_id_g");
        }
        if !missing.is_empty() {
            return (Err(CandidateRejection::MissingMpioSymbols(missing)), false);
        }
        if let (Some(expected), Some(found)) = (expected_mpi_family, detected_mpi_family) {
            if expected != found {
                return (Err(CandidateRejection::MpiFamilyMismatch { expected, found }), false);
            }
        }
    }

    let mut major: c_uint = 0;
    let mut minor: c_uint = 0;
    let mut release: c_uint = 0;
    let rc = unsafe { get_ver(&mut major, &mut minor, &mut release) };
    if rc < 0 {
        return (Err(CandidateRejection::VersionQueryFailed(rc)), true);
    }
    let version = Version { major: major as u8, minor: minor as u8, micro: release as u8 };

    (
        Ok(CandidateProbe {
            version,
            has_set_fapl_mpio,
            has_get_fapl_mpio,
            has_set_dxpl_mpio,
            has_get_dxpl_mpio,
            has_mpio_init_fn,
            has_mpio_id_global,
            detected_mpi_family,
        }),
        true,
    )
}

fn load_mpio_symbols(
    lib: &'static Library,
    driver_id_symbol: MpioDriverIdSymbol,
) -> Option<MpioSymbols> {
    unsafe {
        let set_fapl_mpio_ptr = (*lib
            .get::<Option<unsafe extern "C" fn(hid_t, *mut c_void, *mut c_void) -> herr_t>>(
                b"H5Pset_fapl_mpio",
            )
            .ok()?)?;
        let set_fapl_mpio_int = (*lib
            .get::<Option<unsafe extern "C" fn(hid_t, c_int, c_int) -> herr_t>>(b"H5Pset_fapl_mpio")
            .ok()?)?;
        let get_fapl_mpio_ptr = (*lib
            .get::<Option<unsafe extern "C" fn(hid_t, *mut *mut c_void, *mut *mut c_void) -> herr_t>>(
                b"H5Pget_fapl_mpio",
            )
            .ok()?)?;
        let get_fapl_mpio_int = (*lib
            .get::<Option<unsafe extern "C" fn(hid_t, *mut c_int, *mut c_int) -> herr_t>>(
                b"H5Pget_fapl_mpio",
            )
            .ok()?)?;
        let set_dxpl_mpio = (*lib
            .get::<Option<unsafe extern "C" fn(hid_t, H5FD_mpio_xfer_t) -> herr_t>>(
                b"H5Pset_dxpl_mpio",
            )
            .ok()?)?;
        let get_dxpl_mpio = (*lib
            .get::<Option<unsafe extern "C" fn(hid_t, *mut H5FD_mpio_xfer_t) -> herr_t>>(
                b"H5Pget_dxpl_mpio",
            )
            .ok()?)?;
        let mpio_init_fn = lib
            .get::<Option<unsafe extern "C" fn() -> hid_t>>(b"H5FD_mpio_init")
            .ok()
            .and_then(|sym| *sym);
        let mpio_id_global = lib
            .get::<*const hid_t>(b"H5FD_MPIO_id_g")
            .ok()
            .filter(|sym| !(*sym).is_null())
            .map(|sym| *sym);

        Some(MpioSymbols {
            set_fapl_mpio_ptr,
            set_fapl_mpio_int,
            get_fapl_mpio_ptr,
            get_fapl_mpio_int,
            set_dxpl_mpio,
            get_dxpl_mpio,
            driver_id_symbol,
            mpio_init_fn,
            mpio_id_global,
        })
    }
}

/// Pre-latch initialization and capability verification for the runtime-loaded HDF5 library.
///
/// Probes candidates without creating HDF5 handles or calling MPI, then publishes the
/// loaded library handle, path, version, and MPIO capability atomically into process-global
/// state.
///
/// If a library is already latched:
/// - Returns `Ok(info)` when the latched library satisfies `options`.
/// - Returns `Err(LibraryInitError::AlreadyLatchedWithoutMpio { .. })` when `options.require_mpio`
///   is `true` and the latched library does not support MPIO (never falls back to serial).
pub fn init_library(options: &LibraryInitOptions) -> Result<LibraryInfo, LibraryInitError> {
    if let Some(state) = RUNTIME_STATE.get() {
        let info = state.info();
        validate_latched_info(&info, options)?;
        return Ok(info);
    }

    let _init_guard = INIT_LOCK.lock();

    // Re-check under INIT_LOCK in case a concurrent caller just latched the library.
    if let Some(state) = RUNTIME_STATE.get() {
        let info = state.info();
        validate_latched_info(&info, options)?;
        return Ok(info);
    }

    let effective_family = options.mpi_family.or_else(detect_in_process_mpi_family);
    let candidates = build_candidate_list(options, effective_family);
    let mut attempts = Vec::new();

    for candidate in candidates {
        let lib = match unsafe { Library::new(&candidate) } {
            Ok(lib) => lib,
            Err(e) => {
                attempts.push(CandidateAttempt {
                    path: candidate,
                    reason: CandidateRejection::LoadFailed(e.to_string()),
                });
                continue;
            }
        };

        let (probe_res, invoked_hdf5) =
            probe_candidate_library(&lib, &candidate, options.require_mpio, effective_family);
        let probe = match probe_res {
            Ok(probe) => probe,
            Err(reason) => {
                if invoked_hdf5 {
                    // Never dlclose a library whose HDF5 code ran (may have registered atexit).
                    std::mem::forget(lib);
                }
                attempts.push(CandidateAttempt { path: candidate, reason });
                continue;
            }
        };

        let mpio = match evaluate_candidate_probe(&probe, options.require_mpio, effective_family) {
            Ok(cap) => cap,
            Err(reason) => {
                if invoked_hdf5 {
                    std::mem::forget(lib);
                }
                attempts.push(CandidateAttempt { path: candidate, reason });
                continue;
            }
        };

        // Leak the accepted library handle to prevent dlclose() on exit.
        // HDF5 has problematic cleanup routines that can cause "infinite loop closing library"
        // and SIGSEGV if the library is unloaded while HDF5 internal state still exists.
        let leaked: &'static Library = Box::leak(Box::new(lib));

        let mpio_symbols = match &mpio {
            MpioCapability::Available { driver_id_symbol, .. } => {
                load_mpio_symbols(leaked, *driver_id_symbol)
            }
            MpioCapability::Unavailable(_) => None,
        };

        // Disable HDF5's atexit(H5_term_library) handler BEFORE H5open() runs so process
        // exit never tears down HDF5 while handles/threads are still live, then initialize
        // HDF5 before publishing RUNTIME_STATE so concurrent readers never observe an
        // uninitialized library or half-populated metadata.
        {
            let _lock_guard = LOCK.lock();
            unsafe {
                if let Ok(h5dont_atexit) =
                    leaked.get::<unsafe extern "C" fn() -> herr_t>(b"H5dont_atexit")
                {
                    h5dont_atexit();
                }
                if let Ok(h5open) = leaked.get::<unsafe extern "C" fn() -> herr_t>(b"H5open") {
                    h5open();
                }
            }
        }

        let state = RuntimeState {
            library: leaked,
            path: candidate,
            version: probe.version,
            mpio,
            mpio_symbols,
        };
        let info = state.info();
        let _ = RUNTIME_STATE.set(state);
        return Ok(info);
    }

    if options.require_mpio {
        Err(LibraryInitError::NoParallelLibraryFound { attempts })
    } else {
        Err(LibraryInitError::LoadFailed { attempts })
    }
}

/// Requires a parallel HDF5 library with verified MPIO support before `LIBRARY` is latched.
///
/// If `path` is `Some`, only that library path is probed; if `None`, parallel default
/// candidates (including `libhdf5_openmpi.so` / `libhdf5_mpich.so`) are probed.
/// Never falls back silently to a serial `libhdf5`.
pub fn require_mpio(path: Option<&str>) -> Result<LibraryInfo, LibraryInitError> {
    let opts = match path {
        Some(p) => LibraryInitOptions::require_mpio().with_path(p),
        None => LibraryInitOptions::require_mpio(),
    };
    init_library(&opts)
}

/// Like [`require_mpio`], additionally constraining the MPI implementation family.
pub fn require_mpio_with_family(
    path: Option<&str>,
    family: MpiFamily,
) -> Result<LibraryInfo, LibraryInitError> {
    let opts = match path {
        Some(p) => LibraryInitOptions::require_mpio().with_path(p).with_mpi_family(family),
        None => LibraryInitOptions::require_mpio().with_mpi_family(family),
    };
    init_library(&opts)
}

/// Initialize the HDF5 library by loading it from the specified path.
pub fn init(path: Option<&str>) -> Result<(), String> {
    let opts = match path {
        Some(p) => LibraryInitOptions::new().with_path(p),
        None => LibraryInitOptions::new(),
    };
    init_library(&opts).map(|_| ()).map_err(|e| e.to_string())
}

/// Check if the library is initialized.
pub fn is_initialized() -> bool {
    RUNTIME_STATE.get().is_some()
}

/// Returns the latched library metadata and capability summary, or `None` if not yet latched.
pub fn library_info() -> Option<LibraryInfo> {
    RUNTIME_STATE.get().map(RuntimeState::info)
}

/// Returns `true` if the latched HDF5 library provides verified MPIO support.
pub fn has_mpio() -> bool {
    RUNTIME_STATE.get().is_some_and(|s| s.mpio.is_available())
}

/// Verifies that the currently latched HDF5 library supports MPIO, returning a typed error if not.
pub fn require_latched_mpio() -> Result<LibraryInfo, LibraryInitError> {
    let state = RUNTIME_STATE.get().ok_or(LibraryInitError::NotInitialized)?;
    let info = state.info();
    validate_latched_info(&info, &LibraryInitOptions::require_mpio())?;
    Ok(info)
}

/// Resolves the MPIO virtual file driver ID on the latched parallel HDF5 library.
///
/// Uses `H5FD_mpio_init()` on HDF5 1.x and `H5FD_MPIO_id_g` on HDF5 2.x.
pub fn mpio_driver_id() -> Result<hid_t, LibraryInitError> {
    let state = RUNTIME_STATE.get().ok_or(LibraryInitError::NotInitialized)?;
    let syms = state.mpio_symbols.as_ref().ok_or_else(|| {
        let reason = match &state.mpio {
            MpioCapability::Unavailable(r) => r.clone(),
            MpioCapability::Available { .. } => {
                MpioUnavailableReason::MissingSymbols { missing: vec!["MPIO symbols"] }
            }
        };
        LibraryInitError::AlreadyLatchedWithoutMpio {
            loaded_path: state.path.clone(),
            version: state.version,
            reason,
        }
    })?;

    let _guard = LOCK.lock();
    let id = unsafe {
        match syms.driver_id_symbol {
            MpioDriverIdSymbol::H5fdMpioInit => {
                let init_fn = syms
                    .mpio_init_fn
                    .ok_or(LibraryInitError::InvalidMpioDriverId(H5I_INVALID_HID))?;
                init_fn()
            }
            MpioDriverIdSymbol::H5fdMpioIdGlobal => {
                let ptr = syms
                    .mpio_id_global
                    .filter(|p| !p.is_null())
                    .ok_or(LibraryInitError::InvalidMpioDriverId(H5I_INVALID_HID))?;
                let mut id = *ptr;
                if id == H5I_INVALID_HID {
                    if let Some(init_fn) = syms.mpio_init_fn {
                        id = init_fn();
                    }
                }
                id
            }
        }
    };

    if id == H5I_INVALID_HID || id < 0 {
        return Err(LibraryInitError::InvalidMpioDriverId(id));
    }
    Ok(id)
}

/// Get the library path.
pub fn library_path() -> Option<String> {
    RUNTIME_STATE.get().map(|s| s.path.clone())
}

/// Get the runtime HDF5 library version.
/// Returns None if the library has not been initialized.
pub fn hdf5_version() -> Option<Version> {
    RUNTIME_STATE.get().map(|s| s.version)
}

/// Check if the HDF5 library version is at least the specified version.
/// Returns false if the library has not been initialized.
pub fn hdf5_version_at_least(major: u8, minor: u8, micro: u8) -> bool {
    match RUNTIME_STATE.get() {
        Some(state) => state.version >= Version { major, minor, micro },
        None => false,
    }
}

/// Convert a raw HDF5 type value from H5Iget_type to our H5I_type_t enum.
/// HDF5 1.12 added H5I_MAP and H5I_VOL which shifted all subsequent values.
/// This function normalizes the raw value to match our HDF5 1.12+ enum.
pub fn convert_h5i_type(raw: H5I_type_t) -> H5I_type_t {
    // Our enum uses HDF5 1.12+ values. For HDF5 < 1.12, we need to convert.
    // HDF5 1.10.x enum values:
    //   FILE=1, GROUP=2, DATATYPE=3, DATASPACE=4, DATASET=5, ATTR=6,
    //   REFERENCE=7 (deprecated), VFL=8, GENPROP_CLS=9, GENPROP_LST=10,
    //   ERROR_CLASS=11, ERROR_MSG=12, ERROR_STACK=13, NTYPES=14
    // HDF5 1.12+ enum values:
    //   FILE=1, GROUP=2, DATATYPE=3, DATASPACE=4, DATASET=5, MAP=6, ATTR=7,
    //   VFL=8, VOL=9, GENPROP_CLS=10, GENPROP_LST=11, ERROR_CLASS=12, ...
    if hdf5_version_at_least(1, 12, 0) {
        // No conversion needed for HDF5 1.12+
        raw
    } else {
        // Convert HDF5 1.10.x values to our 1.12+ enum
        let raw_val = raw as i32;
        match raw_val {
            v if v <= 5 => raw,                // FILE through DATASET - same
            6 => H5I_type_t::H5I_ATTR,         // 1.10: ATTR=6 -> 1.12: ATTR=7
            7 => H5I_type_t::H5I_BADID,        // 1.10: REFERENCE (deprecated), map to invalid
            8 => H5I_type_t::H5I_VFL,          // 1.10: VFL=8 -> 1.12: VFL=8 (same)
            9 => H5I_type_t::H5I_GENPROP_CLS,  // 1.10: GENPROP_CLS=9 -> 1.12: GENPROP_CLS=10
            10 => H5I_type_t::H5I_GENPROP_LST, // 1.10: GENPROP_LST=10 -> 1.12: GENPROP_LST=11
            11 => H5I_type_t::H5I_ERROR_CLASS, // 1.10: ERROR_CLASS=11 -> 1.12: ERROR_CLASS=12
            12 => H5I_type_t::H5I_ERROR_MSG,   // 1.10: ERROR_MSG=12 -> 1.12: ERROR_MSG=13
            13 => H5I_type_t::H5I_ERROR_STACK, // 1.10: ERROR_STACK=13 -> 1.12: ERROR_STACK=14
            14 => H5I_type_t::H5I_NTYPES,      // 1.10: NTYPES=14
            _ => H5I_type_t::H5I_BADID,
        }
    }
}

// =============================================================================
// Function loading macros
// =============================================================================

macro_rules! hdf5_function {
    ($name:ident, fn($($arg:ident: $arg_ty:ty),* $(,)?) -> $ret:ty) => {
        #[inline]
        pub unsafe extern "C" fn $name($($arg: $arg_ty),*) -> $ret {
            let lib = get_library();
            let func: Symbol<unsafe extern "C" fn($($arg_ty),*) -> $ret> = lib
                .get(stringify!($name).as_bytes())
                .expect(concat!("Failed to load ", stringify!($name)));
            func($($arg),*)
        }
    };
    ($name:ident, fn($($arg:ident: $arg_ty:ty),* $(,)?)) => {
        #[inline]
        pub unsafe extern "C" fn $name($($arg: $arg_ty),*) {
            let lib = get_library();
            let func: Symbol<unsafe extern "C" fn($($arg_ty),*)> = lib
                .get(stringify!($name).as_bytes())
                .expect(concat!("Failed to load ", stringify!($name)));
            func($($arg),*)
        }
    };
}

// =============================================================================
// HDF5 Functions
// =============================================================================

// H5 (Library)
hdf5_function!(H5open, fn() -> herr_t);
hdf5_function!(H5close, fn() -> herr_t);
hdf5_function!(H5dont_atexit, fn() -> herr_t);
hdf5_function!(
    H5get_libversion,
    fn(majnum: *mut c_uint, minnum: *mut c_uint, relnum: *mut c_uint) -> herr_t
);
hdf5_function!(H5is_library_threadsafe, fn(is_ts: *mut hbool_t) -> herr_t);
hdf5_function!(H5free_memory, fn(mem: *mut c_void) -> herr_t);

// H5I (Identifiers)
hdf5_function!(H5Iget_type, fn(id: hid_t) -> H5I_type_t);
hdf5_function!(H5Iis_valid, fn(id: hid_t) -> htri_t);
hdf5_function!(H5Iinc_ref, fn(id: hid_t) -> c_int);
hdf5_function!(H5Idec_ref, fn(id: hid_t) -> c_int);
hdf5_function!(H5Iget_ref, fn(id: hid_t) -> c_int);
hdf5_function!(H5Iget_file_id, fn(id: hid_t) -> hid_t);
hdf5_function!(H5Iget_name, fn(id: hid_t, name: *mut c_char, size: size_t) -> ssize_t);

// H5F (File)
hdf5_function!(
    H5Fcreate,
    fn(filename: *const c_char, flags: c_uint, fcpl_id: hid_t, fapl_id: hid_t) -> hid_t
);
hdf5_function!(H5Fopen, fn(filename: *const c_char, flags: c_uint, fapl_id: hid_t) -> hid_t);
hdf5_function!(H5Fclose, fn(file_id: hid_t) -> herr_t);
hdf5_function!(H5Fflush, fn(object_id: hid_t, scope: c_int) -> herr_t);
hdf5_function!(H5Fget_filesize, fn(file_id: hid_t, size: *mut hsize_t) -> herr_t);
hdf5_function!(H5Fget_create_plist, fn(file_id: hid_t) -> hid_t);
hdf5_function!(H5Fget_access_plist, fn(file_id: hid_t) -> hid_t);
hdf5_function!(H5Fstart_swmr_write, fn(file_id: hid_t) -> herr_t);
hdf5_function!(H5Fget_freespace, fn(file_id: hid_t) -> hssize_t);
hdf5_function!(H5Fget_intent, fn(file_id: hid_t, intent: *mut c_uint) -> herr_t);
hdf5_function!(H5Fget_obj_count, fn(file_id: hid_t, types: c_uint) -> ssize_t);
hdf5_function!(
    H5Fget_obj_ids,
    fn(file_id: hid_t, types: c_uint, max_objs: size_t, obj_id_list: *mut hid_t) -> ssize_t
);
hdf5_function!(H5Fget_name, fn(obj_id: hid_t, name: *mut c_char, size: size_t) -> ssize_t);

// H5G (Group)
hdf5_function!(
    H5Gcreate2,
    fn(loc_id: hid_t, name: *const c_char, lcpl_id: hid_t, gcpl_id: hid_t, gapl_id: hid_t) -> hid_t
);
hdf5_function!(H5Gopen2, fn(loc_id: hid_t, name: *const c_char, gapl_id: hid_t) -> hid_t);
hdf5_function!(H5Gclose, fn(group_id: hid_t) -> herr_t);
hdf5_function!(H5Gget_create_plist, fn(group_id: hid_t) -> hid_t);
hdf5_function!(H5Gget_info, fn(loc_id: hid_t, ginfo: *mut H5G_info_t) -> herr_t);
hdf5_function!(H5Gcreate_anon, fn(loc_id: hid_t, gcpl_id: hid_t, gapl_id: hid_t) -> hid_t);

// H5D (Dataset)
hdf5_function!(
    H5Dcreate2,
    fn(
        loc_id: hid_t,
        name: *const c_char,
        type_id: hid_t,
        space_id: hid_t,
        lcpl_id: hid_t,
        dcpl_id: hid_t,
        dapl_id: hid_t,
    ) -> hid_t
);
hdf5_function!(H5Dopen2, fn(loc_id: hid_t, name: *const c_char, dapl_id: hid_t) -> hid_t);
hdf5_function!(H5Dclose, fn(dset_id: hid_t) -> herr_t);
hdf5_function!(H5Dget_space, fn(dset_id: hid_t) -> hid_t);
hdf5_function!(H5Dget_type, fn(dset_id: hid_t) -> hid_t);
hdf5_function!(H5Dget_create_plist, fn(dset_id: hid_t) -> hid_t);
hdf5_function!(H5Dget_access_plist, fn(dset_id: hid_t) -> hid_t);
hdf5_function!(H5Dget_storage_size, fn(dset_id: hid_t) -> hsize_t);
hdf5_function!(
    H5Dread,
    fn(
        dset_id: hid_t,
        mem_type_id: hid_t,
        mem_space_id: hid_t,
        file_space_id: hid_t,
        xfer_plist_id: hid_t,
        buf: *mut c_void,
    ) -> herr_t
);
hdf5_function!(
    H5Dwrite,
    fn(
        dset_id: hid_t,
        mem_type_id: hid_t,
        mem_space_id: hid_t,
        file_space_id: hid_t,
        xfer_plist_id: hid_t,
        buf: *const c_void,
    ) -> herr_t
);
hdf5_function!(H5Dset_extent, fn(dset_id: hid_t, size: *const hsize_t) -> herr_t);
hdf5_function!(H5Dflush, fn(dset_id: hid_t) -> herr_t);
hdf5_function!(H5Drefresh, fn(dset_id: hid_t) -> herr_t);
/// H5Dget_num_chunks - Available in HDF5 1.10.5+
/// Returns None if the function is not available (HDF5 < 1.10.5)
pub unsafe fn H5Dget_num_chunks(
    dset_id: hid_t,
    fspace_id: hid_t,
    nchunks: *mut hsize_t,
) -> Option<herr_t> {
    let lib = get_library();
    let func: Option<Symbol<unsafe extern "C" fn(hid_t, hid_t, *mut hsize_t) -> herr_t>> =
        lib.get(b"H5Dget_num_chunks").ok();
    func.map(|f| f(dset_id, fspace_id, nchunks))
}

/// H5Dget_chunk_info - Available in HDF5 1.10.5+
/// Returns None if the function is not available (HDF5 < 1.10.5)
pub unsafe fn H5Dget_chunk_info(
    dset_id: hid_t,
    fspace_id: hid_t,
    chk_idx: hsize_t,
    offset: *mut hsize_t,
    filter_mask: *mut c_uint,
    addr: *mut haddr_t,
    size: *mut hsize_t,
) -> Option<herr_t> {
    let lib = get_library();
    let func: Option<
        Symbol<
            unsafe extern "C" fn(
                hid_t,
                hid_t,
                hsize_t,
                *mut hsize_t,
                *mut c_uint,
                *mut haddr_t,
                *mut hsize_t,
            ) -> herr_t,
        >,
    > = lib.get(b"H5Dget_chunk_info").ok();
    func.map(|f| f(dset_id, fspace_id, chk_idx, offset, filter_mask, addr, size))
}
hdf5_function!(
    H5Dcreate_anon,
    fn(loc_id: hid_t, type_id: hid_t, space_id: hid_t, dcpl_id: hid_t, dapl_id: hid_t) -> hid_t
);
hdf5_function!(H5Dget_offset, fn(dset_id: hid_t) -> haddr_t);

// H5S (Dataspace)
hdf5_function!(H5Screate, fn(type_: H5S_class_t) -> hid_t);
hdf5_function!(
    H5Screate_simple,
    fn(rank: c_int, dims: *const hsize_t, maxdims: *const hsize_t) -> hid_t
);
hdf5_function!(H5Scopy, fn(space_id: hid_t) -> hid_t);
hdf5_function!(H5Sclose, fn(space_id: hid_t) -> herr_t);
hdf5_function!(H5Sget_simple_extent_ndims, fn(space_id: hid_t) -> c_int);
hdf5_function!(
    H5Sget_simple_extent_dims,
    fn(space_id: hid_t, dims: *mut hsize_t, maxdims: *mut hsize_t) -> c_int
);
hdf5_function!(H5Sget_simple_extent_npoints, fn(space_id: hid_t) -> hssize_t);
hdf5_function!(H5Sget_simple_extent_type, fn(space_id: hid_t) -> H5S_class_t);
hdf5_function!(
    H5Sselect_hyperslab,
    fn(
        space_id: hid_t,
        op: H5S_seloper_t,
        start: *const hsize_t,
        stride: *const hsize_t,
        count: *const hsize_t,
        block: *const hsize_t,
    ) -> herr_t
);
hdf5_function!(
    H5Sselect_elements,
    fn(space_id: hid_t, op: H5S_seloper_t, num_elements: size_t, coord: *const hsize_t) -> herr_t
);
hdf5_function!(H5Sselect_all, fn(space_id: hid_t) -> herr_t);
hdf5_function!(H5Sselect_none, fn(space_id: hid_t) -> herr_t);
hdf5_function!(H5Sselect_valid, fn(space_id: hid_t) -> htri_t);
hdf5_function!(H5Sget_select_npoints, fn(space_id: hid_t) -> hssize_t);
hdf5_function!(H5Sget_select_type, fn(space_id: hid_t) -> H5S_sel_type);
hdf5_function!(H5Sget_select_elem_npoints, fn(space_id: hid_t) -> hssize_t);
hdf5_function!(
    H5Sget_select_elem_pointlist,
    fn(space_id: hid_t, startpoint: hsize_t, numpoints: hsize_t, buf: *mut hsize_t) -> herr_t
);
hdf5_function!(H5Sis_regular_hyperslab, fn(space_id: hid_t) -> htri_t);
hdf5_function!(
    H5Sget_regular_hyperslab,
    fn(
        space_id: hid_t,
        start: *mut hsize_t,
        stride: *mut hsize_t,
        count: *mut hsize_t,
        block: *mut hsize_t,
    ) -> herr_t
);
hdf5_function!(
    H5Sencode2,
    fn(obj_id: hid_t, buf: *mut c_void, nalloc: *mut size_t, fapl: hid_t) -> herr_t
);
hdf5_function!(H5Sdecode, fn(buf: *const c_void) -> hid_t);

// H5T (Datatype)
hdf5_function!(H5Tcreate, fn(type_: H5T_class_t, size: size_t) -> hid_t);
hdf5_function!(H5Tcopy, fn(type_id: hid_t) -> hid_t);
hdf5_function!(H5Tclose, fn(type_id: hid_t) -> herr_t);
hdf5_function!(H5Tequal, fn(type1_id: hid_t, type2_id: hid_t) -> htri_t);
hdf5_function!(H5Tget_class, fn(type_id: hid_t) -> H5T_class_t);
hdf5_function!(H5Tget_size, fn(type_id: hid_t) -> size_t);
hdf5_function!(H5Tget_super, fn(type_id: hid_t) -> hid_t);
hdf5_function!(H5Tget_native_type, fn(type_id: hid_t, direction: c_int) -> hid_t);
hdf5_function!(H5Tget_order, fn(type_id: hid_t) -> H5T_order_t);
hdf5_function!(H5Tget_sign, fn(type_id: hid_t) -> H5T_sign_t);
hdf5_function!(H5Tget_precision, fn(type_id: hid_t) -> size_t);
hdf5_function!(H5Tget_offset, fn(type_id: hid_t) -> c_int);
hdf5_function!(
    H5Tget_fields,
    fn(
        type_id: hid_t,
        spos: *mut size_t,
        epos: *mut size_t,
        esize: *mut size_t,
        mpos: *mut size_t,
        msize: *mut size_t,
    ) -> herr_t
);
hdf5_function!(H5Tget_ebias, fn(type_id: hid_t) -> size_t);
hdf5_function!(H5Tget_norm, fn(type_id: hid_t) -> H5T_norm_t);
hdf5_function!(H5Tget_inpad, fn(type_id: hid_t) -> H5T_pad_t);
hdf5_function!(H5Tget_nmembers, fn(type_id: hid_t) -> c_int);
hdf5_function!(H5Tget_member_name, fn(type_id: hid_t, membno: c_uint) -> *mut c_char);
hdf5_function!(H5Tget_member_offset, fn(type_id: hid_t, membno: c_uint) -> size_t);
hdf5_function!(H5Tget_member_type, fn(type_id: hid_t, membno: c_uint) -> hid_t);
hdf5_function!(
    H5Tget_member_value,
    fn(type_id: hid_t, membno: c_uint, value: *mut c_void) -> herr_t
);
hdf5_function!(H5Tget_array_ndims, fn(type_id: hid_t) -> c_int);
hdf5_function!(H5Tget_array_dims2, fn(type_id: hid_t, dims: *mut hsize_t) -> c_int);
hdf5_function!(H5Tget_cset, fn(type_id: hid_t) -> H5T_cset_t);
hdf5_function!(H5Tget_strpad, fn(type_id: hid_t) -> H5T_str_t);
hdf5_function!(H5Tis_variable_str, fn(type_id: hid_t) -> htri_t);
hdf5_function!(H5Tset_size, fn(type_id: hid_t, size: size_t) -> herr_t);
hdf5_function!(H5Tset_order, fn(type_id: hid_t, order: H5T_order_t) -> herr_t);
hdf5_function!(H5Tset_precision, fn(type_id: hid_t, prec: size_t) -> herr_t);
hdf5_function!(H5Tset_offset, fn(type_id: hid_t, offset: size_t) -> herr_t);
hdf5_function!(H5Tset_cset, fn(type_id: hid_t, cset: H5T_cset_t) -> herr_t);
hdf5_function!(H5Tset_strpad, fn(type_id: hid_t, strpad: H5T_str_t) -> herr_t);
hdf5_function!(H5Tset_ebias, fn(type_id: hid_t, ebias: size_t) -> herr_t);
hdf5_function!(H5Tset_norm, fn(type_id: hid_t, norm: H5T_norm_t) -> herr_t);
hdf5_function!(H5Tset_inpad, fn(type_id: hid_t, inpad: H5T_pad_t) -> herr_t);
hdf5_function!(
    H5Tset_fields,
    fn(
        type_id: hid_t,
        spos: size_t,
        epos: size_t,
        esize: size_t,
        mpos: size_t,
        msize: size_t,
    ) -> herr_t
);
hdf5_function!(
    H5Tinsert,
    fn(parent_id: hid_t, name: *const c_char, offset: size_t, member_id: hid_t) -> herr_t
);
hdf5_function!(H5Tarray_create2, fn(base_id: hid_t, ndims: c_uint, dim: *const hsize_t) -> hid_t);
hdf5_function!(H5Tenum_create, fn(base_id: hid_t) -> hid_t);
hdf5_function!(
    H5Tenum_insert,
    fn(type_id: hid_t, name: *const c_char, value: *const c_void) -> herr_t
);
hdf5_function!(H5Tvlen_create, fn(base_id: hid_t) -> hid_t);
hdf5_function!(
    H5Tcommit2,
    fn(
        loc_id: hid_t,
        name: *const c_char,
        type_id: hid_t,
        lcpl_id: hid_t,
        tcpl_id: hid_t,
        tapl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(H5Tcommitted, fn(type_id: hid_t) -> htri_t);
hdf5_function!(
    H5Tfind,
    fn(src_id: hid_t, dst_id: hid_t, pcdata: *mut *mut H5T_cdata_t) -> H5T_conv_t
);
hdf5_function!(H5Tcompiler_conv, fn(src_id: hid_t, dst_id: hid_t) -> htri_t);
hdf5_function!(
    H5Tconvert,
    fn(
        src_id: hid_t,
        dst_id: hid_t,
        nelmts: size_t,
        buf: *mut c_void,
        background: *mut c_void,
        plist_id: hid_t,
    ) -> herr_t
);
hdf5_function!(H5Tdetect_class, fn(type_id: hid_t, cls: H5T_class_t) -> htri_t);
hdf5_function!(H5Tget_pad, fn(type_id: hid_t, lsb: *mut H5T_pad_t, msb: *mut H5T_pad_t) -> herr_t);
hdf5_function!(H5Tset_pad, fn(type_id: hid_t, lsb: H5T_pad_t, msb: H5T_pad_t) -> herr_t);
hdf5_function!(H5Tset_sign, fn(type_id: hid_t, sign: H5T_sign_t) -> herr_t);
hdf5_function!(H5Topen2, fn(loc_id: hid_t, name: *const c_char, tapl_id: hid_t) -> hid_t);

// H5A (Attribute)
hdf5_function!(
    H5Acreate2,
    fn(
        loc_id: hid_t,
        attr_name: *const c_char,
        type_id: hid_t,
        space_id: hid_t,
        acpl_id: hid_t,
        aapl_id: hid_t,
    ) -> hid_t
);
hdf5_function!(H5Aopen, fn(obj_id: hid_t, attr_name: *const c_char, aapl_id: hid_t) -> hid_t);
hdf5_function!(
    H5Aopen_by_idx,
    fn(
        loc_id: hid_t,
        obj_name: *const c_char,
        idx_type: H5_index_t,
        order: H5_iter_order_t,
        n: hsize_t,
        aapl_id: hid_t,
        lapl_id: hid_t,
    ) -> hid_t
);
hdf5_function!(H5Aclose, fn(attr_id: hid_t) -> herr_t);
hdf5_function!(H5Aread, fn(attr_id: hid_t, type_id: hid_t, buf: *mut c_void) -> herr_t);
hdf5_function!(H5Awrite, fn(attr_id: hid_t, type_id: hid_t, buf: *const c_void) -> herr_t);
hdf5_function!(H5Aget_space, fn(attr_id: hid_t) -> hid_t);
hdf5_function!(H5Aget_type, fn(attr_id: hid_t) -> hid_t);
hdf5_function!(H5Aget_name, fn(attr_id: hid_t, buf_size: size_t, buf: *mut c_char) -> ssize_t);
hdf5_function!(H5Aget_storage_size, fn(attr_id: hid_t) -> hsize_t);
hdf5_function!(H5Adelete, fn(loc_id: hid_t, name: *const c_char) -> herr_t);
hdf5_function!(H5Aexists, fn(obj_id: hid_t, attr_name: *const c_char) -> htri_t);
hdf5_function!(H5Aget_num_attrs, fn(loc_id: hid_t) -> c_int);
hdf5_function!(H5Aget_create_plist, fn(attr_id: hid_t) -> hid_t);
hdf5_function!(
    H5Aget_info_by_name,
    fn(
        loc_id: hid_t,
        obj_name: *const c_char,
        attr_name: *const c_char,
        ainfo: *mut H5A_info_t,
        lapl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(
    H5Aiterate2,
    fn(
        loc_id: hid_t,
        idx_type: H5_index_t,
        order: H5_iter_order_t,
        idx: *mut hsize_t,
        op: Option<
            unsafe extern "C" fn(hid_t, *const c_char, *const H5A_info_t, *mut c_void) -> herr_t,
        >,
        op_data: *mut c_void,
    ) -> herr_t
);

// H5L (Link)
hdf5_function!(
    H5Lcreate_hard,
    fn(
        cur_loc: hid_t,
        cur_name: *const c_char,
        dst_loc: hid_t,
        dst_name: *const c_char,
        lcpl_id: hid_t,
        lapl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(
    H5Lcreate_soft,
    fn(
        link_target: *const c_char,
        link_loc_id: hid_t,
        link_name: *const c_char,
        lcpl_id: hid_t,
        lapl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(
    H5Lcreate_external,
    fn(
        file_name: *const c_char,
        obj_name: *const c_char,
        link_loc_id: hid_t,
        link_name: *const c_char,
        lcpl_id: hid_t,
        lapl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(H5Ldelete, fn(loc_id: hid_t, name: *const c_char, lapl_id: hid_t) -> herr_t);
hdf5_function!(H5Lexists, fn(loc_id: hid_t, name: *const c_char, lapl_id: hid_t) -> htri_t);
hdf5_function!(
    H5Lmove,
    fn(
        src_loc: hid_t,
        src_name: *const c_char,
        dst_loc: hid_t,
        dst_name: *const c_char,
        lcpl_id: hid_t,
        lapl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(
    H5Literate2,
    fn(
        grp_id: hid_t,
        idx_type: H5_index_t,
        order: H5_iter_order_t,
        idx: *mut hsize_t,
        op: Option<
            unsafe extern "C" fn(hid_t, *const c_char, *const H5L_info2_t, *mut c_void) -> herr_t,
        >,
        op_data: *mut c_void,
    ) -> herr_t
);

/// Version-dependent wrapper for H5Literate
/// Uses H5Literate2 on HDF5 1.12.0+ and H5Literate on earlier versions
pub unsafe fn H5Literate(
    grp_id: hid_t,
    idx_type: H5_index_t,
    order: H5_iter_order_t,
    idx: *mut hsize_t,
    op: H5L_iterate2_t,
    op_data: *mut c_void,
) -> herr_t {
    if hdf5_version_at_least(1, 12, 0) {
        H5Literate2(grp_id, idx_type, order, idx, op, op_data)
    } else {
        // In HDF5 1.10.x, the function is called "H5Literate" (no version suffix)
        // H5L_info_t and H5L_info2_t have the same structure for our purposes
        let lib = get_library();
        type IterateFn = unsafe extern "C" fn(
            hid_t,
            H5_index_t,
            H5_iter_order_t,
            *mut hsize_t,
            Option<
                unsafe extern "C" fn(
                    hid_t,
                    *const c_char,
                    *const H5L_info2_t,
                    *mut c_void,
                ) -> herr_t,
            >,
            *mut c_void,
        ) -> herr_t;
        let func: Symbol<IterateFn> = lib.get(b"H5Literate").expect("Failed to load H5Literate");
        func(grp_id, idx_type, order, idx, op, op_data)
    }
}

hdf5_function!(
    H5Lget_info2,
    fn(loc_id: hid_t, name: *const c_char, linfo: *mut H5L_info2_t, lapl_id: hid_t) -> herr_t
);

/// Version-dependent wrapper for H5Lget_info
/// Uses H5Lget_info2 on HDF5 1.12.0+ and H5Lget_info on earlier versions
pub unsafe fn H5Lget_info(
    loc_id: hid_t,
    name: *const c_char,
    linfo: *mut H5L_info_t,
    lapl_id: hid_t,
) -> herr_t {
    if hdf5_version_at_least(1, 12, 0) {
        H5Lget_info2(loc_id, name, linfo, lapl_id)
    } else {
        // In HDF5 1.10.x, the function is called "H5Lget_info" (no version suffix)
        let lib = get_library();
        type InfoFn = unsafe extern "C" fn(hid_t, *const c_char, *mut H5L_info_t, hid_t) -> herr_t;
        let func: Symbol<InfoFn> = lib.get(b"H5Lget_info").expect("Failed to load H5Lget_info");
        func(loc_id, name, linfo, lapl_id)
    }
}

// H5O (Object)
hdf5_function!(H5Oopen, fn(loc_id: hid_t, name: *const c_char, lapl_id: hid_t) -> hid_t);
hdf5_function!(H5Oclose, fn(object_id: hid_t) -> herr_t);
hdf5_function!(
    H5Ocopy,
    fn(
        src_loc_id: hid_t,
        src_name: *const c_char,
        dst_loc_id: hid_t,
        dst_name: *const c_char,
        ocpypl_id: hid_t,
        lcpl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(H5Oget_info3, fn(loc_id: hid_t, oinfo: *mut H5O_info2_t, fields: c_uint) -> herr_t);
hdf5_function!(
    H5Oget_info_by_name3,
    fn(
        loc_id: hid_t,
        name: *const c_char,
        oinfo: *mut H5O_info2_t,
        fields: c_uint,
        lapl_id: hid_t,
    ) -> herr_t
);
hdf5_function!(H5Oopen_by_token, fn(loc_id: hid_t, token: H5O_token_t) -> hid_t);
hdf5_function!(H5Oset_comment, fn(obj_id: hid_t, comment: *const c_char) -> herr_t);
hdf5_function!(H5Oget_comment, fn(obj_id: hid_t, comment: *mut c_char, bufsize: size_t) -> ssize_t);

// Pre-1.12 functions (loaded conditionally)

/// H5Oget_info1 - Available in HDF5 1.10.3+
/// Note: H5Oget_info1 has only 2 parameters (no fields), unlike H5Oget_info2/3
/// Returns None if the function is not available
pub unsafe fn H5Oget_info1(loc_id: hid_t, oinfo: *mut H5O_info1_t) -> Option<herr_t> {
    let lib = get_library();
    let func: Option<Symbol<unsafe extern "C" fn(hid_t, *mut H5O_info1_t) -> herr_t>> =
        lib.get(b"H5Oget_info1").ok();
    func.map(|f| f(loc_id, oinfo))
}

/// H5Oget_info_by_name1 - Available in HDF5 1.10.3+
/// Note: H5Oget_info_by_name1 has only 4 parameters (no fields), unlike version 2/3
/// Returns None if the function is not available
pub unsafe fn H5Oget_info_by_name1(
    loc_id: hid_t,
    name: *const c_char,
    oinfo: *mut H5O_info1_t,
    lapl_id: hid_t,
) -> Option<herr_t> {
    let lib = get_library();
    let func: Option<
        Symbol<unsafe extern "C" fn(hid_t, *const c_char, *mut H5O_info1_t, hid_t) -> herr_t>,
    > = lib.get(b"H5Oget_info_by_name1").ok();
    func.map(|f| f(loc_id, name, oinfo, lapl_id))
}

/// H5Oopen_by_addr - Available in all HDF5 versions
pub unsafe fn H5Oopen_by_addr(loc_id: hid_t, addr: haddr_t) -> hid_t {
    let lib = get_library();
    let func: Symbol<unsafe extern "C" fn(hid_t, haddr_t) -> hid_t> =
        lib.get(b"H5Oopen_by_addr").expect("Failed to load H5Oopen_by_addr");
    func(loc_id, addr)
}

/// H5Sencode - Version-dependent wrapper
/// Uses H5Sencode2 on HDF5 1.12.0+ and original H5Sencode on earlier versions
pub unsafe fn H5Sencode(
    obj_id: hid_t,
    buf: *mut c_void,
    nalloc: *mut size_t,
    fapl: hid_t,
) -> herr_t {
    if hdf5_version_at_least(1, 12, 0) {
        H5Sencode2(obj_id, buf, nalloc, fapl)
    } else {
        // In HDF5 1.10.x, the function is called "H5Sencode" (not "H5Sencode1")
        // Load it dynamically with the correct symbol name
        let lib = get_library();
        let func: Symbol<unsafe extern "C" fn(hid_t, *mut c_void, *mut size_t) -> herr_t> =
            lib.get(b"H5Sencode").expect("Failed to load H5Sencode");
        func(obj_id, buf, nalloc)
    }
}

// H5P (Property List)
hdf5_function!(H5Pcreate, fn(cls_id: hid_t) -> hid_t);
hdf5_function!(H5Pcopy, fn(plist_id: hid_t) -> hid_t);
hdf5_function!(H5Pclose, fn(plist_id: hid_t) -> herr_t);
hdf5_function!(H5Pget_class, fn(plist_id: hid_t) -> hid_t);
hdf5_function!(H5Pequal, fn(id1: hid_t, id2: hid_t) -> htri_t);
hdf5_function!(H5Pexist, fn(plist_id: hid_t, name: *const c_char) -> htri_t);
hdf5_function!(H5Pset_create_intermediate_group, fn(plist_id: hid_t, crt_intmd: c_uint) -> herr_t);
hdf5_function!(
    H5Pset_type_conv_cb,
    fn(dxpl_id: hid_t, op: H5T_conv_except_func_t, operate_data: *mut c_void) -> herr_t
);
hdf5_function!(H5Pset_char_encoding, fn(plist_id: hid_t, encoding: H5T_cset_t) -> herr_t);
hdf5_function!(H5Pset_chunk, fn(plist_id: hid_t, ndims: c_int, dim: *const hsize_t) -> herr_t);
hdf5_function!(H5Pget_chunk, fn(plist_id: hid_t, max_ndims: c_int, dim: *mut hsize_t) -> c_int);
hdf5_function!(H5Pset_layout, fn(plist_id: hid_t, layout: H5D_layout_t) -> herr_t);
hdf5_function!(H5Pget_layout, fn(plist_id: hid_t) -> H5D_layout_t);
hdf5_function!(H5Pset_deflate, fn(plist_id: hid_t, level: c_uint) -> herr_t);
hdf5_function!(H5Pset_shuffle, fn(plist_id: hid_t) -> herr_t);
hdf5_function!(H5Pset_fletcher32, fn(plist_id: hid_t) -> herr_t);
hdf5_function!(H5Pset_nbit, fn(plist_id: hid_t) -> herr_t);
hdf5_function!(
    H5Pset_scaleoffset,
    fn(plist_id: hid_t, scale_type: c_int, scale_factor: c_int) -> herr_t
);
hdf5_function!(
    H5Pset_szip,
    fn(plist_id: hid_t, options_mask: c_uint, pixels_per_block: c_uint) -> herr_t
);
hdf5_function!(
    H5Pset_filter,
    fn(
        plist_id: hid_t,
        filter: H5Z_filter_t,
        flags: c_uint,
        cd_nelmts: size_t,
        cd_values: *const c_uint,
    ) -> herr_t
);
hdf5_function!(H5Pget_nfilters, fn(plist_id: hid_t) -> c_int);
hdf5_function!(
    H5Pget_filter2,
    fn(
        plist_id: hid_t,
        filter: c_uint,
        flags: *mut c_uint,
        cd_nelmts: *mut size_t,
        cd_values: *mut c_uint,
        namelen: size_t,
        name: *mut c_char,
        filter_config: *mut c_uint,
    ) -> H5Z_filter_t
);
hdf5_function!(
    H5Pget_filter_by_id2,
    fn(
        plist_id: hid_t,
        filter_id: H5Z_filter_t,
        flags: *mut c_uint,
        cd_nelmts: *mut size_t,
        cd_values: *mut c_uint,
        namelen: size_t,
        name: *mut c_char,
        filter_config: *mut c_uint,
    ) -> herr_t
);
hdf5_function!(
    H5Pmodify_filter,
    fn(
        plist_id: hid_t,
        filter: H5Z_filter_t,
        flags: c_uint,
        cd_nelmts: size_t,
        cd_values: *const c_uint,
    ) -> herr_t
);
hdf5_function!(
    H5Pset_fill_value,
    fn(plist_id: hid_t, type_id: hid_t, value: *const c_void) -> herr_t
);
hdf5_function!(
    H5Pget_fill_value,
    fn(plist_id: hid_t, type_id: hid_t, value: *mut c_void) -> herr_t
);
hdf5_function!(H5Pfill_value_defined, fn(plist_id: hid_t, status: *mut H5D_fill_value_t) -> herr_t);
hdf5_function!(H5Pset_alloc_time, fn(plist_id: hid_t, alloc_time: H5D_alloc_time_t) -> herr_t);
hdf5_function!(H5Pget_alloc_time, fn(plist_id: hid_t, alloc_time: *mut H5D_alloc_time_t) -> herr_t);
hdf5_function!(H5Pset_fill_time, fn(plist_id: hid_t, fill_time: H5D_fill_time_t) -> herr_t);
hdf5_function!(H5Pget_fill_time, fn(plist_id: hid_t, fill_time: *mut H5D_fill_time_t) -> herr_t);
hdf5_function!(
    H5Pset_chunk_cache,
    fn(dapl_id: hid_t, rdcc_nslots: size_t, rdcc_nbytes: size_t, rdcc_w0: c_double) -> herr_t
);
hdf5_function!(
    H5Pget_chunk_cache,
    fn(
        dapl_id: hid_t,
        rdcc_nslots: *mut size_t,
        rdcc_nbytes: *mut size_t,
        rdcc_w0: *mut c_double,
    ) -> herr_t
);
hdf5_function!(
    H5Pset_libver_bounds,
    fn(fapl_id: hid_t, low: H5F_libver_t, high: H5F_libver_t) -> herr_t
);
hdf5_function!(
    H5Pget_libver_bounds,
    fn(fapl_id: hid_t, low: *mut H5F_libver_t, high: *mut H5F_libver_t) -> herr_t
);
hdf5_function!(H5Pset_fclose_degree, fn(fapl_id: hid_t, degree: H5F_close_degree_t) -> herr_t);
hdf5_function!(H5Pget_fclose_degree, fn(fapl_id: hid_t, degree: *mut H5F_close_degree_t) -> herr_t);
hdf5_function!(H5Pset_userblock, fn(plist_id: hid_t, size: hsize_t) -> herr_t);
hdf5_function!(H5Pget_userblock, fn(plist_id: hid_t, size: *mut hsize_t) -> herr_t);
hdf5_function!(H5Pset_copy_object, fn(plist_id: hid_t, copy_options: c_uint) -> herr_t);
hdf5_function!(H5Pget_copy_object, fn(plist_id: hid_t, copy_options: *mut c_uint) -> herr_t);
hdf5_function!(H5Pset_link_creation_order, fn(plist_id: hid_t, crt_order_flags: c_uint) -> herr_t);
hdf5_function!(
    H5Pget_link_creation_order,
    fn(plist_id: hid_t, crt_order_flags: *mut c_uint) -> herr_t
);
hdf5_function!(H5Pset_attr_creation_order, fn(plist_id: hid_t, crt_order_flags: c_uint) -> herr_t);
hdf5_function!(
    H5Pget_attr_creation_order,
    fn(plist_id: hid_t, crt_order_flags: *mut c_uint) -> herr_t
);
hdf5_function!(H5Pset_efile_prefix, fn(dapl_id: hid_t, prefix: *const c_char) -> herr_t);
hdf5_function!(
    H5Pget_efile_prefix,
    fn(dapl_id: hid_t, prefix: *mut c_char, size: size_t) -> ssize_t
);
hdf5_function!(H5Pset_elink_file_cache_size, fn(plist_id: hid_t, efc_size: c_uint) -> herr_t);
hdf5_function!(H5Pget_elink_file_cache_size, fn(plist_id: hid_t, efc_size: *mut c_uint) -> herr_t);
hdf5_function!(
    H5Pset_core_write_tracking,
    fn(fapl_id: hid_t, is_enabled: hbool_t, page_size: size_t) -> herr_t
);
hdf5_function!(
    H5Pget_core_write_tracking,
    fn(fapl_id: hid_t, is_enabled: *mut hbool_t, page_size: *mut size_t) -> herr_t
);

// Additional property list functions
hdf5_function!(H5Pget_driver, fn(plist_id: hid_t) -> hid_t);
hdf5_function!(
    H5Pset_fapl_core,
    fn(fapl_id: hid_t, increment: size_t, backing_store: hbool_t) -> herr_t
);
hdf5_function!(
    H5Pset_fapl_family,
    fn(fapl_id: hid_t, memb_size: hsize_t, memb_fapl_id: hid_t) -> herr_t
);
hdf5_function!(
    H5Pset_fapl_log,
    fn(fapl_id: hid_t, logfile: *const c_char, flags: c_uint, buf_size: size_t) -> herr_t
);
hdf5_function!(
    H5Pset_fapl_multi,
    fn(
        fapl_id: hid_t,
        memb_map: *const H5F_mem_t,
        memb_fapl: *const hid_t,
        memb_name: *const *const c_char,
        memb_addr: *const haddr_t,
        relax: hbool_t,
    ) -> herr_t
);
hdf5_function!(H5Pset_fapl_sec2, fn(fapl_id: hid_t) -> herr_t);
hdf5_function!(H5Pset_fapl_stdio, fn(fapl_id: hid_t) -> herr_t);
hdf5_function!(H5Pget_class_name, fn(pclass_id: hid_t) -> *mut c_char);
hdf5_function!(H5Pget_nprops, fn(plist_id: hid_t, nprops: *mut size_t) -> herr_t);
hdf5_function!(H5Pisa_class, fn(plist_id: hid_t, pclass_id: hid_t) -> htri_t);
hdf5_function!(
    H5Piterate,
    fn(
        plist_id: hid_t,
        idx: *mut c_int,
        iter_func: Option<unsafe extern "C" fn(hid_t, *const c_char, *mut c_void) -> herr_t>,
        iter_data: *mut c_void,
    ) -> c_int
);
hdf5_function!(
    H5Pset_vlen_mem_manager,
    fn(
        plist_id: hid_t,
        alloc_func: Option<unsafe extern "C" fn(size_t, *mut c_void) -> *mut c_void>,
        alloc_info: *mut c_void,
        free_func: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        free_info: *mut c_void,
    ) -> herr_t
);
hdf5_function!(
    H5Pget_fapl_core,
    fn(fapl_id: hid_t, increment: *mut size_t, backing_store: *mut hbool_t) -> herr_t
);
hdf5_function!(
    H5Pget_fapl_family,
    fn(fapl_id: hid_t, memb_size: *mut hsize_t, memb_fapl_id: *mut hid_t) -> herr_t
);
hdf5_function!(
    H5Pget_fapl_multi,
    fn(
        fapl_id: hid_t,
        memb_map: *mut H5F_mem_t,
        memb_fapl: *mut hid_t,
        memb_name: *mut *mut c_char,
        memb_addr: *mut haddr_t,
        relax: *mut hbool_t,
    ) -> herr_t
);

// Additional H5P functions
hdf5_function!(H5Pall_filters_avail, fn(plist_id: hid_t) -> htri_t);
hdf5_function!(
    H5Pget_alignment,
    fn(fapl_id: hid_t, threshold: *mut hsize_t, alignment: *mut hsize_t) -> herr_t
);
hdf5_function!(
    H5Pset_alignment,
    fn(fapl_id: hid_t, threshold: hsize_t, alignment: hsize_t) -> herr_t
);
hdf5_function!(
    H5Pget_attr_phase_change,
    fn(plist_id: hid_t, max_compact: *mut c_uint, min_dense: *mut c_uint) -> herr_t
);
hdf5_function!(
    H5Pset_attr_phase_change,
    fn(plist_id: hid_t, max_compact: c_uint, min_dense: c_uint) -> herr_t
);
hdf5_function!(
    H5Pget_cache,
    fn(
        fapl_id: hid_t,
        mdc_nelmts: *mut c_int,
        rdcc_nslots: *mut size_t,
        rdcc_nbytes: *mut size_t,
        rdcc_w0: *mut c_double,
    ) -> herr_t
);
hdf5_function!(
    H5Pset_cache,
    fn(
        fapl_id: hid_t,
        mdc_nelmts: c_int,
        rdcc_nslots: size_t,
        rdcc_nbytes: size_t,
        rdcc_w0: c_double,
    ) -> herr_t
);
hdf5_function!(
    H5Pget_external,
    fn(
        plist_id: hid_t,
        idx: c_uint,
        name_size: size_t,
        name: *mut c_char,
        offset: *mut HDoff_t,
        size: *mut hsize_t,
    ) -> herr_t
);
hdf5_function!(
    H5Pset_external,
    fn(plist_id: hid_t, name: *const c_char, offset: HDoff_t, size: hsize_t) -> herr_t
);
hdf5_function!(H5Pget_external_count, fn(plist_id: hid_t) -> c_int);
hdf5_function!(H5Pget_gc_references, fn(fapl_id: hid_t, gc_ref: *mut c_uint) -> herr_t);
hdf5_function!(H5Pset_gc_references, fn(fapl_id: hid_t, gc_ref: c_uint) -> herr_t);
hdf5_function!(
    H5Pget_mdc_config,
    fn(fapl_id: hid_t, config_ptr: *mut H5AC_cache_config_t) -> herr_t
);
hdf5_function!(
    H5Pset_mdc_config,
    fn(fapl_id: hid_t, config_ptr: *const H5AC_cache_config_t) -> herr_t
);
hdf5_function!(H5Pget_meta_block_size, fn(fapl_id: hid_t, size: *mut hsize_t) -> herr_t);
hdf5_function!(H5Pset_meta_block_size, fn(fapl_id: hid_t, size: hsize_t) -> herr_t);
hdf5_function!(H5Pget_obj_track_times, fn(plist_id: hid_t, track_times: *mut hbool_t) -> herr_t);
hdf5_function!(H5Pset_obj_track_times, fn(plist_id: hid_t, track_times: hbool_t) -> herr_t);
hdf5_function!(H5Pget_sieve_buf_size, fn(fapl_id: hid_t, size: *mut size_t) -> herr_t);
hdf5_function!(H5Pset_sieve_buf_size, fn(fapl_id: hid_t, size: size_t) -> herr_t);
hdf5_function!(H5Pget_small_data_block_size, fn(fapl_id: hid_t, size: *mut hsize_t) -> herr_t);
hdf5_function!(H5Pset_small_data_block_size, fn(fapl_id: hid_t, size: hsize_t) -> herr_t);
hdf5_function!(
    H5Pset_fapl_split,
    fn(
        fapl_id: hid_t,
        meta_ext: *const c_char,
        meta_plist_id: hid_t,
        raw_ext: *const c_char,
        raw_plist_id: hid_t,
    ) -> herr_t
);
hdf5_function!(H5Pget_char_encoding, fn(plist_id: hid_t, encoding: *mut H5T_cset_t) -> herr_t);

// Additional H5P functions for file creation
hdf5_function!(H5Pget_istore_k, fn(plist_id: hid_t, ik: *mut c_uint) -> herr_t);
hdf5_function!(H5Pset_istore_k, fn(plist_id: hid_t, ik: c_uint) -> herr_t);
hdf5_function!(H5Pget_sym_k, fn(plist_id: hid_t, ik: *mut c_uint, lk: *mut c_uint) -> herr_t);
hdf5_function!(
    H5Pset_sizes,
    fn(plist_id: hid_t, sizeof_addr: size_t, sizeof_size: size_t) -> herr_t
);
hdf5_function!(
    H5Pget_link_phase_change,
    fn(plist_id: hid_t, max_compact: *mut c_uint, min_dense: *mut c_uint) -> herr_t
);
hdf5_function!(
    H5Pset_link_phase_change,
    fn(plist_id: hid_t, max_compact: c_uint, min_dense: c_uint) -> herr_t
);
hdf5_function!(H5Pset_sym_k, fn(plist_id: hid_t, ik: c_uint, lk: c_uint) -> herr_t);
hdf5_function!(
    H5Pget_sizes,
    fn(plist_id: hid_t, sizeof_addr: *mut size_t, sizeof_size: *mut size_t) -> herr_t
);
hdf5_function!(H5Pget_shared_mesg_nindexes, fn(plist_id: hid_t, nindexes: *mut c_uint) -> herr_t);
hdf5_function!(H5Pset_shared_mesg_nindexes, fn(plist_id: hid_t, nindexes: c_uint) -> herr_t);
hdf5_function!(
    H5Pget_shared_mesg_index,
    fn(
        plist_id: hid_t,
        index_num: c_uint,
        mesg_type_flags: *mut c_uint,
        min_mesg_size: *mut c_uint,
    ) -> herr_t
);
hdf5_function!(
    H5Pset_shared_mesg_index,
    fn(
        plist_id: hid_t,
        index_num: c_uint,
        mesg_type_flags: c_uint,
        min_mesg_size: c_uint,
    ) -> herr_t
);
hdf5_function!(
    H5Pget_shared_mesg_phase_change,
    fn(plist_id: hid_t, max_list: *mut c_uint, min_btree: *mut c_uint) -> herr_t
);
hdf5_function!(
    H5Pset_shared_mesg_phase_change,
    fn(plist_id: hid_t, max_list: c_uint, min_btree: c_uint) -> herr_t
);
hdf5_function!(
    H5Pget_create_intermediate_group,
    fn(plist_id: hid_t, crt_intmd: *mut c_uint) -> herr_t
);

// MPIO property list functions (loaded dynamically without panicking on serial libraries)

/// `H5Pset_fapl_mpio` for pointer-ABI MPI handles (e.g. Open MPI).
/// Returns `None` if the loaded library does not support MPIO.
///
/// # Safety
///
/// The latched parallel `libhdf5` must use pointer-sized MPI handles, `fapl_id` must be a
/// valid FAPL identifier, `comm`/`info` must be valid MPI handles (or `MPI_INFO_NULL`), and
/// MPI must be initialized on a permitted thread.
pub unsafe fn H5Pset_fapl_mpio_ptr(
    fapl_id: hid_t,
    comm: *mut c_void,
    info: *mut c_void,
) -> Option<herr_t> {
    let syms = RUNTIME_STATE.get()?.mpio_symbols.as_ref()?;
    Some((syms.set_fapl_mpio_ptr)(fapl_id, comm, info))
}

/// `H5Pset_fapl_mpio` for `c_int`-ABI MPI handles (e.g. MPICH).
/// Returns `None` if the loaded library does not support MPIO.
///
/// # Safety
///
/// The latched parallel `libhdf5` must use `c_int`-sized MPI handles, `fapl_id` must be a
/// valid FAPL identifier, `comm`/`info` must be valid MPI handles (or `MPI_INFO_NULL`), and
/// MPI must be initialized on a permitted thread.
pub unsafe fn H5Pset_fapl_mpio_int(fapl_id: hid_t, comm: c_int, info: c_int) -> Option<herr_t> {
    let syms = RUNTIME_STATE.get()?.mpio_symbols.as_ref()?;
    Some((syms.set_fapl_mpio_int)(fapl_id, comm, info))
}

/// `H5Pset_fapl_mpio` dispatched by [`RawMpiComm`] / [`RawMpiInfo`] C handle ABI.
///
/// Returns `Err(LibraryInitError::MpiHandleAbiMismatch)` if `comm` and `info` have
/// different ABIs, or `Err(LibraryInitError::AlreadyLatchedWithoutMpio)` /
/// `Err(LibraryInitError::NotInitialized)` if MPIO is unavailable.
///
/// # Safety
///
/// `comm` and `info` must be valid MPI handles (or `MPI_INFO_NULL`) matching the C handle
/// ABI of the in-process `libmpi` used by the latched parallel `libhdf5`, `fapl_id` must be
/// a valid FAPL identifier, and MPI must be initialized on a permitted thread.
pub unsafe fn H5Pset_fapl_mpio(
    fapl_id: hid_t,
    comm: RawMpiComm,
    info: RawMpiInfo,
) -> Result<herr_t, LibraryInitError> {
    let state = RUNTIME_STATE.get().ok_or(LibraryInitError::NotInitialized)?;
    let syms = state.mpio_symbols.as_ref().ok_or_else(|| {
        let reason = match &state.mpio {
            MpioCapability::Unavailable(r) => r.clone(),
            MpioCapability::Available { .. } => {
                MpioUnavailableReason::MissingSymbols { missing: vec!["H5Pset_fapl_mpio"] }
            }
        };
        LibraryInitError::AlreadyLatchedWithoutMpio {
            loaded_path: state.path.clone(),
            version: state.version,
            reason,
        }
    })?;
    match (comm, info) {
        (RawMpiComm::Pointer(c), RawMpiInfo::Pointer(i)) => {
            Ok((syms.set_fapl_mpio_ptr)(fapl_id, c, i))
        }
        (RawMpiComm::Int(c), RawMpiInfo::Int(i)) => Ok((syms.set_fapl_mpio_int)(fapl_id, c, i)),
        (c, i) => Err(LibraryInitError::MpiHandleAbiMismatch { comm: c.abi(), info: i.abi() }),
    }
}

/// `H5Pget_fapl_mpio` for pointer-ABI MPI handles (e.g. Open MPI).
/// Returns `None` if the loaded library does not support MPIO.
///
/// # Safety
///
/// The latched parallel `libhdf5` must use pointer-sized MPI handles, `comm`/`info` must be
/// valid writable out-pointers (or null if ignored by HDF5), and this collective call must
/// run between `MPI_Init*` and `MPI_Finalize` on a permitted thread.
pub unsafe fn H5Pget_fapl_mpio_ptr(
    fapl_id: hid_t,
    comm: *mut *mut c_void,
    info: *mut *mut c_void,
) -> Option<herr_t> {
    let syms = RUNTIME_STATE.get()?.mpio_symbols.as_ref()?;
    Some((syms.get_fapl_mpio_ptr)(fapl_id, comm, info))
}

/// `H5Pget_fapl_mpio` for `c_int`-ABI MPI handles (e.g. MPICH).
/// Returns `None` if the loaded library does not support MPIO.
///
/// # Safety
///
/// The latched parallel `libhdf5` must use `c_int`-sized MPI handles, `comm`/`info` must be
/// valid writable out-pointers (or null if ignored by HDF5), and this collective call must
/// run between `MPI_Init*` and `MPI_Finalize` on a permitted thread.
pub unsafe fn H5Pget_fapl_mpio_int(
    fapl_id: hid_t,
    comm: *mut c_int,
    info: *mut c_int,
) -> Option<herr_t> {
    let syms = RUNTIME_STATE.get()?.mpio_symbols.as_ref()?;
    Some((syms.get_fapl_mpio_int)(fapl_id, comm, info))
}

/// `H5Pget_fapl_mpio` dispatched by [`MpiHandleAbi`].
///
/// # Safety
///
/// `abi` must match the C `MPI_Comm` / `MPI_Info` width of the in-process `libmpi`.
/// On success, HDF5 returns duplicated MPI handles that the caller must free.
pub unsafe fn H5Pget_fapl_mpio(
    fapl_id: hid_t,
    abi: MpiHandleAbi,
) -> Result<(herr_t, RawMpiComm, RawMpiInfo), LibraryInitError> {
    let state = RUNTIME_STATE.get().ok_or(LibraryInitError::NotInitialized)?;
    let syms = state.mpio_symbols.as_ref().ok_or_else(|| {
        let reason = match &state.mpio {
            MpioCapability::Unavailable(r) => r.clone(),
            MpioCapability::Available { .. } => {
                MpioUnavailableReason::MissingSymbols { missing: vec!["H5Pget_fapl_mpio"] }
            }
        };
        LibraryInitError::AlreadyLatchedWithoutMpio {
            loaded_path: state.path.clone(),
            version: state.version,
            reason,
        }
    })?;
    match abi {
        MpiHandleAbi::Pointer => {
            let mut comm: *mut c_void = std::ptr::null_mut();
            let mut info: *mut c_void = std::ptr::null_mut();
            let rc = (syms.get_fapl_mpio_ptr)(fapl_id, &mut comm, &mut info);
            Ok((rc, RawMpiComm::Pointer(comm), RawMpiInfo::Pointer(info)))
        }
        MpiHandleAbi::Int => {
            let mut comm: c_int = 0;
            let mut info: c_int = 0;
            let rc = (syms.get_fapl_mpio_int)(fapl_id, &mut comm, &mut info);
            Ok((rc, RawMpiComm::Int(comm), RawMpiInfo::Int(info)))
        }
    }
}

/// `H5Pset_dxpl_mpio` - sets the MPI-IO dataset transfer mode (`H5FD_mpio_xfer_t`).
/// Returns `None` if the loaded library does not support MPIO.
///
/// # Safety
///
/// `dxpl_id` must be a valid HDF5 dataset transfer property list identifier, and HDF5 calls
/// must be synchronized via [`LOCK`].
pub unsafe fn H5Pset_dxpl_mpio(dxpl_id: hid_t, xfer_mode: H5FD_mpio_xfer_t) -> Option<herr_t> {
    let syms = RUNTIME_STATE.get()?.mpio_symbols.as_ref()?;
    Some((syms.set_dxpl_mpio)(dxpl_id, xfer_mode))
}

/// `H5Pget_dxpl_mpio` - queries the MPI-IO dataset transfer mode (`H5FD_mpio_xfer_t`).
/// Returns `None` if the loaded library does not support MPIO.
///
/// # Safety
///
/// `dxpl_id` must be a valid HDF5 dataset transfer property list identifier, `xfer_mode` must
/// be a valid writable pointer, and HDF5 calls must be synchronized via [`LOCK`].
pub unsafe fn H5Pget_dxpl_mpio(dxpl_id: hid_t, xfer_mode: *mut H5FD_mpio_xfer_t) -> Option<herr_t> {
    let syms = RUNTIME_STATE.get()?.mpio_symbols.as_ref()?;
    Some((syms.get_dxpl_mpio)(dxpl_id, xfer_mode))
}

/// `H5Pget_mpio_actual_io_mode` - how HDF5 actually did the last transfer
/// (`H5D_mpio_actual_io_mode_t`, HDF5 1.8.8+).
///
/// Returns `None` if the loaded library does not support MPIO or lacks the symbol (serial
/// builds, or a parallel build older than 1.8.8).
///
/// # Safety
///
/// `dxpl_id` must be a valid HDF5 dataset transfer property list identifier,
/// `actual_io_mode` must be a valid writable pointer, and HDF5 calls must be synchronized
/// via [`LOCK`].
pub unsafe fn H5Pget_mpio_actual_io_mode(
    dxpl_id: hid_t,
    actual_io_mode: *mut H5D_mpio_actual_io_mode_t,
) -> Option<herr_t> {
    type Fn_ = unsafe extern "C" fn(hid_t, *mut H5D_mpio_actual_io_mode_t) -> herr_t;
    if !has_mpio() {
        return None;
    }
    let func: Symbol<Fn_> = get_library().get(b"H5Pget_mpio_actual_io_mode").ok()?;
    Some(func(dxpl_id, actual_io_mode))
}

/// `H5Pget_mpio_no_collective_cause` - why the last transfer was not collective (HDF5 1.8.8+).
///
/// Returns `None` if the loaded library does not support MPIO or lacks the symbol (serial
/// builds, or a parallel build older than 1.8.8).
///
/// # Safety
///
/// `dxpl_id` must be a valid HDF5 dataset transfer property list identifier, both cause
/// pointers must be valid writable pointers, and HDF5 calls must be synchronized via [`LOCK`].
pub unsafe fn H5Pget_mpio_no_collective_cause(
    dxpl_id: hid_t,
    local_no_collective_cause: *mut u32,
    global_no_collective_cause: *mut u32,
) -> Option<herr_t> {
    type Fn_ = unsafe extern "C" fn(hid_t, *mut u32, *mut u32) -> herr_t;
    if !has_mpio() {
        return None;
    }
    let func: Symbol<Fn_> = get_library().get(b"H5Pget_mpio_no_collective_cause").ok()?;
    Some(func(dxpl_id, local_no_collective_cause, global_no_collective_cause))
}

// H5R (Reference)
hdf5_function!(
    H5Rcreate_object,
    fn(loc_id: hid_t, name: *const c_char, oapl_id: hid_t, ref_ptr: *mut H5R_ref_t) -> herr_t
);
hdf5_function!(
    H5Ropen_object,
    fn(ref_ptr: *mut H5R_ref_t, rapl_id: hid_t, oapl_id: hid_t) -> hid_t
);
hdf5_function!(H5Rdestroy, fn(ref_ptr: *mut H5R_ref_t) -> herr_t);
hdf5_function!(
    H5Rget_obj_type3,
    fn(ref_ptr: *mut H5R_ref_t, rapl_id: hid_t, obj_type: *mut H5O_type_t) -> herr_t
);

// Legacy H5R functions (v1.8-1.10)
hdf5_function!(
    H5Rcreate,
    fn(
        ref_ptr: *mut c_void,
        loc_id: hid_t,
        name: *const c_char,
        ref_type: H5R_type_t,
        space_id: hid_t,
    ) -> herr_t
);
// H5Rdereference2 - HDF5 1.10.0+ signature (4 parameters)
hdf5_function!(
    H5Rdereference2,
    fn(obj_id: hid_t, oapl_id: hid_t, ref_type: H5R_type_t, ref_ptr: *const c_void) -> hid_t
);

/// Alias for H5Rdereference2 for backward compatibility
#[inline]
pub unsafe fn H5Rdereference(
    obj_id: hid_t,
    oapl_id: hid_t,
    ref_type: H5R_type_t,
    ref_ptr: *const c_void,
) -> hid_t {
    H5Rdereference2(obj_id, oapl_id, ref_type, ref_ptr)
}
hdf5_function!(
    H5Rget_obj_type2,
    fn(
        id: hid_t,
        ref_type: H5R_type_t,
        ref_ptr: *const c_void,
        obj_type: *mut H5O_type_t,
    ) -> herr_t
);

// H5E (Error)
hdf5_function!(
    H5Eget_msg,
    fn(msg_id: hid_t, type_: *mut c_int, msg: *mut c_char, size: size_t) -> ssize_t
);
// H5Epush2 is a variadic function - not supported via dlopen wrapper
hdf5_function!(
    H5Ewalk2,
    fn(
        err_stack: hid_t,
        direction: c_int,
        func: Option<unsafe extern "C" fn(c_uint, *const H5E_error2_t, *mut c_void) -> herr_t>,
        client_data: *mut c_void,
    ) -> herr_t
);
hdf5_function!(H5Eclear2, fn(err_stack: hid_t) -> herr_t);
hdf5_function!(H5Eget_current_stack, fn() -> hid_t);
hdf5_function!(H5Eprint2, fn(err_stack: hid_t, stream: *mut libc::FILE) -> herr_t);
hdf5_function!(
    H5Eset_auto2,
    fn(err_stack: hid_t, func: H5E_auto2_t, client_data: *mut c_void) -> herr_t
);

// H5Z (Filter)
hdf5_function!(H5Zfilter_avail, fn(id: H5Z_filter_t) -> htri_t);
hdf5_function!(H5Zget_filter_info, fn(filter: H5Z_filter_t, filter_config: *mut c_uint) -> herr_t);
hdf5_function!(H5Zregister, fn(cls: *const H5Z_class2_t) -> herr_t);

// Note: Property list class IDs (H5P_CLS_*) are now defined below using define_native_type! macro.
// The old manual definitions have been removed to avoid conflicts.
// The default property list functions (H5P_FILE_CREATE, H5P_FILE_ACCESS, etc.) are also defined
// below using define_native_type! macro with the H5P_LST_* symbols.

// =============================================================================
// Predefined datatype IDs (loaded at runtime)
// =============================================================================

macro_rules! define_native_type {
    ($name:ident, $symbol:literal) => {
        pastey::paste! {
            static [<_ $name _STORAGE>]: OnceLock<hid_t> = OnceLock::new();

            pub fn [<$name _get>]() -> hid_t {
                *[<_ $name _STORAGE>].get_or_init(|| {
                    let lib = get_library();
                    unsafe {
                        let id_ptr: Symbol<*const hid_t> = lib.get($symbol.as_bytes()).expect(concat!("Failed to load ", $symbol));
                        **id_ptr
                    }
                })
            }

            pub fn $name() -> hid_t { [<$name _get>]() }
        }
    };
    // Variant that uses version-dependent symbol names (for version compatibility)
    // First symbol is for HDF5 1.12+, second is for HDF5 1.10.x
    // In HDF5 < 1.12, the _ID_g symbols exist but contain invalid values,
    // so we must use the _g symbols instead.
    ($name:ident, $symbol_new:literal, $symbol_old:literal) => {
        pastey::paste! {
            static [<_ $name _STORAGE>]: OnceLock<hid_t> = OnceLock::new();

            pub fn [<$name _get>]() -> hid_t {
                *[<_ $name _STORAGE>].get_or_init(|| {
                    let lib = get_library();
                    unsafe {
                        // Use version to determine which symbol to load
                        // HDF5 1.12+ uses _ID_g symbols, older versions use _g symbols
                        let symbol_name = if hdf5_version_at_least(1, 12, 0) {
                            $symbol_new
                        } else {
                            $symbol_old
                        };
                        let id_ptr: Symbol<*const hid_t> = lib.get(symbol_name.as_bytes())
                            .expect(concat!("Failed to load ", $symbol_new, " or ", $symbol_old));
                        **id_ptr
                    }
                })
            }

            pub fn $name() -> hid_t { [<$name _get>]() }
        }
    };
}

define_native_type!(H5T_NATIVE_INT8, "H5T_NATIVE_INT8_g");
define_native_type!(H5T_NATIVE_INT16, "H5T_NATIVE_INT16_g");
define_native_type!(H5T_NATIVE_INT32, "H5T_NATIVE_INT32_g");
define_native_type!(H5T_NATIVE_INT64, "H5T_NATIVE_INT64_g");
define_native_type!(H5T_NATIVE_UINT8, "H5T_NATIVE_UINT8_g");
define_native_type!(H5T_NATIVE_UINT16, "H5T_NATIVE_UINT16_g");
define_native_type!(H5T_NATIVE_UINT32, "H5T_NATIVE_UINT32_g");
define_native_type!(H5T_NATIVE_UINT64, "H5T_NATIVE_UINT64_g");
define_native_type!(H5T_NATIVE_FLOAT, "H5T_NATIVE_FLOAT_g");
define_native_type!(H5T_NATIVE_DOUBLE, "H5T_NATIVE_DOUBLE_g");
define_native_type!(H5T_C_S1, "H5T_C_S1_g");
define_native_type!(H5T_STD_REF_OBJ, "H5T_STD_REF_OBJ_g");
define_native_type!(H5T_STD_REF, "H5T_STD_REF_g");

// IEEE float types
define_native_type!(H5T_IEEE_F32BE, "H5T_IEEE_F32BE_g");
define_native_type!(H5T_IEEE_F32LE, "H5T_IEEE_F32LE_g");
define_native_type!(H5T_IEEE_F64BE, "H5T_IEEE_F64BE_g");
define_native_type!(H5T_IEEE_F64LE, "H5T_IEEE_F64LE_g");

// Standard integer types
define_native_type!(H5T_STD_I8BE, "H5T_STD_I8BE_g");
define_native_type!(H5T_STD_I8LE, "H5T_STD_I8LE_g");
define_native_type!(H5T_STD_I16BE, "H5T_STD_I16BE_g");
define_native_type!(H5T_STD_I16LE, "H5T_STD_I16LE_g");
define_native_type!(H5T_STD_I32BE, "H5T_STD_I32BE_g");
define_native_type!(H5T_STD_I32LE, "H5T_STD_I32LE_g");
define_native_type!(H5T_STD_I64BE, "H5T_STD_I64BE_g");
define_native_type!(H5T_STD_I64LE, "H5T_STD_I64LE_g");
define_native_type!(H5T_STD_U8BE, "H5T_STD_U8BE_g");
define_native_type!(H5T_STD_U8LE, "H5T_STD_U8LE_g");
define_native_type!(H5T_STD_U16BE, "H5T_STD_U16BE_g");
define_native_type!(H5T_STD_U16LE, "H5T_STD_U16LE_g");
define_native_type!(H5T_STD_U32BE, "H5T_STD_U32BE_g");
define_native_type!(H5T_STD_U32LE, "H5T_STD_U32LE_g");
define_native_type!(H5T_STD_U64BE, "H5T_STD_U64BE_g");
define_native_type!(H5T_STD_U64LE, "H5T_STD_U64LE_g");

// Bitfield types
define_native_type!(H5T_STD_B8BE, "H5T_STD_B8BE_g");
define_native_type!(H5T_STD_B8LE, "H5T_STD_B8LE_g");
define_native_type!(H5T_STD_B16BE, "H5T_STD_B16BE_g");
define_native_type!(H5T_STD_B16LE, "H5T_STD_B16LE_g");
define_native_type!(H5T_STD_B32BE, "H5T_STD_B32BE_g");
define_native_type!(H5T_STD_B32LE, "H5T_STD_B32LE_g");
define_native_type!(H5T_STD_B64BE, "H5T_STD_B64BE_g");
define_native_type!(H5T_STD_B64LE, "H5T_STD_B64LE_g");

// Reference type
define_native_type!(H5T_STD_REF_DSETREG, "H5T_STD_REF_DSETREG_g");

// Time types
define_native_type!(H5T_UNIX_D32BE, "H5T_UNIX_D32BE_g");
define_native_type!(H5T_UNIX_D32LE, "H5T_UNIX_D32LE_g");
define_native_type!(H5T_UNIX_D64BE, "H5T_UNIX_D64BE_g");
define_native_type!(H5T_UNIX_D64LE, "H5T_UNIX_D64LE_g");

// String/VAX types
define_native_type!(H5T_FORTRAN_S1, "H5T_FORTRAN_S1_g");
define_native_type!(H5T_VAX_F32, "H5T_VAX_F32_g");
define_native_type!(H5T_VAX_F64, "H5T_VAX_F64_g");

// Additional native types
define_native_type!(H5T_NATIVE_SCHAR, "H5T_NATIVE_SCHAR_g");
define_native_type!(H5T_NATIVE_UCHAR, "H5T_NATIVE_UCHAR_g");
define_native_type!(H5T_NATIVE_SHORT, "H5T_NATIVE_SHORT_g");
define_native_type!(H5T_NATIVE_USHORT, "H5T_NATIVE_USHORT_g");
define_native_type!(H5T_NATIVE_INT, "H5T_NATIVE_INT_g");
define_native_type!(H5T_NATIVE_UINT, "H5T_NATIVE_UINT_g");
define_native_type!(H5T_NATIVE_LONG, "H5T_NATIVE_LONG_g");
define_native_type!(H5T_NATIVE_ULONG, "H5T_NATIVE_ULONG_g");
define_native_type!(H5T_NATIVE_LLONG, "H5T_NATIVE_LLONG_g");
define_native_type!(H5T_NATIVE_ULLONG, "H5T_NATIVE_ULLONG_g");
define_native_type!(H5T_NATIVE_LDOUBLE, "H5T_NATIVE_LDOUBLE_g");
define_native_type!(H5T_NATIVE_B8, "H5T_NATIVE_B8_g");
define_native_type!(H5T_NATIVE_B16, "H5T_NATIVE_B16_g");
define_native_type!(H5T_NATIVE_B32, "H5T_NATIVE_B32_g");
define_native_type!(H5T_NATIVE_B64, "H5T_NATIVE_B64_g");
define_native_type!(H5T_NATIVE_OPAQUE, "H5T_NATIVE_OPAQUE_g");
define_native_type!(H5T_NATIVE_HADDR, "H5T_NATIVE_HADDR_g");
define_native_type!(H5T_NATIVE_HSIZE, "H5T_NATIVE_HSIZE_g");
define_native_type!(H5T_NATIVE_HSSIZE, "H5T_NATIVE_HSSIZE_g");
define_native_type!(H5T_NATIVE_HERR, "H5T_NATIVE_HERR_g");
define_native_type!(H5T_NATIVE_HBOOL, "H5T_NATIVE_HBOOL_g");
define_native_type!(H5T_NATIVE_INT_LEAST8, "H5T_NATIVE_INT_LEAST8_g");
define_native_type!(H5T_NATIVE_UINT_LEAST8, "H5T_NATIVE_UINT_LEAST8_g");
define_native_type!(H5T_NATIVE_INT_FAST8, "H5T_NATIVE_INT_FAST8_g");
define_native_type!(H5T_NATIVE_UINT_FAST8, "H5T_NATIVE_UINT_FAST8_g");
define_native_type!(H5T_NATIVE_INT_LEAST16, "H5T_NATIVE_INT_LEAST16_g");
define_native_type!(H5T_NATIVE_UINT_LEAST16, "H5T_NATIVE_UINT_LEAST16_g");
define_native_type!(H5T_NATIVE_INT_FAST16, "H5T_NATIVE_INT_FAST16_g");
define_native_type!(H5T_NATIVE_UINT_FAST16, "H5T_NATIVE_UINT_FAST16_g");
define_native_type!(H5T_NATIVE_INT_LEAST32, "H5T_NATIVE_INT_LEAST32_g");
define_native_type!(H5T_NATIVE_UINT_LEAST32, "H5T_NATIVE_UINT_LEAST32_g");
define_native_type!(H5T_NATIVE_INT_FAST32, "H5T_NATIVE_INT_FAST32_g");
define_native_type!(H5T_NATIVE_UINT_FAST32, "H5T_NATIVE_UINT_FAST32_g");
define_native_type!(H5T_NATIVE_INT_LEAST64, "H5T_NATIVE_INT_LEAST64_g");
define_native_type!(H5T_NATIVE_UINT_LEAST64, "H5T_NATIVE_UINT_LEAST64_g");
define_native_type!(H5T_NATIVE_INT_FAST64, "H5T_NATIVE_INT_FAST64_g");
define_native_type!(H5T_NATIVE_UINT_FAST64, "H5T_NATIVE_UINT_FAST64_g");

// =============================================================================
// Error class and message IDs (loaded at runtime)
// =============================================================================

// Major error classes
define_native_type!(H5E_ERR_CLS, "H5E_ERR_CLS_g");
define_native_type!(H5E_NONE_MAJOR, "H5E_NONE_MAJOR_g");
define_native_type!(H5E_ARGS, "H5E_ARGS_g");
define_native_type!(H5E_RESOURCE, "H5E_RESOURCE_g");
define_native_type!(H5E_INTERNAL, "H5E_INTERNAL_g");
define_native_type!(H5E_FILE, "H5E_FILE_g");
define_native_type!(H5E_IO, "H5E_IO_g");
define_native_type!(H5E_FUNC, "H5E_FUNC_g");
define_native_type!(H5E_ATOM, "H5E_ATOM_g");
define_native_type!(H5E_ID, "H5E_ID_g");
define_native_type!(H5E_CACHE, "H5E_CACHE_g");
define_native_type!(H5E_LINK, "H5E_LINK_g");
define_native_type!(H5E_BTREE, "H5E_BTREE_g");
define_native_type!(H5E_SYM, "H5E_SYM_g");
define_native_type!(H5E_HEAP, "H5E_HEAP_g");
define_native_type!(H5E_OHDR, "H5E_OHDR_g");
define_native_type!(H5E_DATATYPE, "H5E_DATATYPE_g");
define_native_type!(H5E_DATASPACE, "H5E_DATASPACE_g");
define_native_type!(H5E_DATASET, "H5E_DATASET_g");
define_native_type!(H5E_STORAGE, "H5E_STORAGE_g");
define_native_type!(H5E_PLIST, "H5E_PLIST_g");
define_native_type!(H5E_ATTR, "H5E_ATTR_g");
define_native_type!(H5E_PLINE, "H5E_PLINE_g");
define_native_type!(H5E_EFL, "H5E_EFL_g");
define_native_type!(H5E_REFERENCE, "H5E_REFERENCE_g");
define_native_type!(H5E_VFL, "H5E_VFL_g");
define_native_type!(H5E_TST, "H5E_TST_g");
define_native_type!(H5E_RS, "H5E_RS_g");
define_native_type!(H5E_PLUGIN, "H5E_PLUGIN_g");
define_native_type!(H5E_SLIST, "H5E_SLIST_g");
define_native_type!(H5E_FSPACE, "H5E_FSPACE_g");
define_native_type!(H5E_SOHM, "H5E_SOHM_g");
define_native_type!(H5E_ERROR, "H5E_ERROR_g");
define_native_type!(H5E_PATH, "H5E_PATH_g");

// Minor error codes
define_native_type!(H5E_NONE_MINOR, "H5E_NONE_MINOR_g");
define_native_type!(H5E_ALIGNMENT, "H5E_ALIGNMENT_g");
define_native_type!(H5E_ALREADYEXISTS, "H5E_ALREADYEXISTS_g");
define_native_type!(H5E_ALREADYINIT, "H5E_ALREADYINIT_g");
define_native_type!(H5E_BADATOM, "H5E_BADATOM_g");
define_native_type!(H5E_BADID, "H5E_BADID_g");
define_native_type!(H5E_LOGFAIL, "H5E_LOGFAIL_g");
define_native_type!(H5E_LOGGING, "H5E_LOGGING_g");
define_native_type!(H5E_BADFILE, "H5E_BADFILE_g");
define_native_type!(H5E_BADGROUP, "H5E_BADGROUP_g");
define_native_type!(H5E_BADITER, "H5E_BADITER_g");
define_native_type!(H5E_BADMESG, "H5E_BADMESG_g");
define_native_type!(H5E_BADRANGE, "H5E_BADRANGE_g");
define_native_type!(H5E_BADSELECT, "H5E_BADSELECT_g");
define_native_type!(H5E_BADSIZE, "H5E_BADSIZE_g");
define_native_type!(H5E_BADTYPE, "H5E_BADTYPE_g");
define_native_type!(H5E_BADVALUE, "H5E_BADVALUE_g");
define_native_type!(H5E_CALLBACK, "H5E_CALLBACK_g");
define_native_type!(H5E_CANAPPLY, "H5E_CANAPPLY_g");
define_native_type!(H5E_CANTALLOC, "H5E_CANTALLOC_g");
define_native_type!(H5E_CANTATTACH, "H5E_CANTATTACH_g");
define_native_type!(H5E_CANTCLIP, "H5E_CANTCLIP_g");
define_native_type!(H5E_CANTCLOSEFILE, "H5E_CANTCLOSEFILE_g");
define_native_type!(H5E_CANTCLOSEOBJ, "H5E_CANTCLOSEOBJ_g");
define_native_type!(H5E_CANTCOMPARE, "H5E_CANTCOMPARE_g");
define_native_type!(H5E_CANTCOMPUTE, "H5E_CANTCOMPUTE_g");
define_native_type!(H5E_CANTCONVERT, "H5E_CANTCONVERT_g");
define_native_type!(H5E_CANTCOPY, "H5E_CANTCOPY_g");
define_native_type!(H5E_CANTCOUNT, "H5E_CANTCOUNT_g");
define_native_type!(H5E_CANTCREATE, "H5E_CANTCREATE_g");
define_native_type!(H5E_CANTDEC, "H5E_CANTDEC_g");
define_native_type!(H5E_CANTDECODE, "H5E_CANTDECODE_g");
define_native_type!(H5E_CANTDELETE, "H5E_CANTDELETE_g");
define_native_type!(H5E_CANTDIRTY, "H5E_CANTDIRTY_g");
define_native_type!(H5E_CANTENCODE, "H5E_CANTENCODE_g");
define_native_type!(H5E_CANTEXPUNGE, "H5E_CANTEXPUNGE_g");
define_native_type!(H5E_CANTEXTEND, "H5E_CANTEXTEND_g");
define_native_type!(H5E_CANTFILTER, "H5E_CANTFILTER_g");
define_native_type!(H5E_CANTFLUSH, "H5E_CANTFLUSH_g");
define_native_type!(H5E_CANTFREE, "H5E_CANTFREE_g");
define_native_type!(H5E_CANTGC, "H5E_CANTGC_g");
define_native_type!(H5E_CANTGET, "H5E_CANTGET_g");
define_native_type!(H5E_CANTGETSIZE, "H5E_CANTGETSIZE_g");
define_native_type!(H5E_CANTINC, "H5E_CANTINC_g");
define_native_type!(H5E_CANTINIT, "H5E_CANTINIT_g");
define_native_type!(H5E_CANTINS, "H5E_CANTINS_g");
define_native_type!(H5E_CANTINSERT, "H5E_CANTINSERT_g");
define_native_type!(H5E_CANTLIST, "H5E_CANTLIST_g");
define_native_type!(H5E_CANTLOAD, "H5E_CANTLOAD_g");
define_native_type!(H5E_CANTLOCK, "H5E_CANTLOCK_g");
define_native_type!(H5E_CANTMARKDIRTY, "H5E_CANTMARKDIRTY_g");
define_native_type!(H5E_CANTMERGE, "H5E_CANTMERGE_g");
define_native_type!(H5E_CANTMODIFY, "H5E_CANTMODIFY_g");
define_native_type!(H5E_CANTMOVE, "H5E_CANTMOVE_g");
define_native_type!(H5E_CANTNEXT, "H5E_CANTNEXT_g");
define_native_type!(H5E_CANTOPENFILE, "H5E_CANTOPENFILE_g");
define_native_type!(H5E_CANTOPENOBJ, "H5E_CANTOPENOBJ_g");
define_native_type!(H5E_CANTOPERATE, "H5E_CANTOPERATE_g");
define_native_type!(H5E_CANTPACK, "H5E_CANTPACK_g");
define_native_type!(H5E_CANTPIN, "H5E_CANTPIN_g");
define_native_type!(H5E_CANTPROTECT, "H5E_CANTPROTECT_g");
define_native_type!(H5E_CANTRECV, "H5E_CANTRECV_g");
define_native_type!(H5E_CANTREDISTRIBUTE, "H5E_CANTREDISTRIBUTE_g");
define_native_type!(H5E_CANTREGISTER, "H5E_CANTREGISTER_g");
define_native_type!(H5E_CANTRELEASE, "H5E_CANTRELEASE_g");
define_native_type!(H5E_CANTREMOVE, "H5E_CANTREMOVE_g");
define_native_type!(H5E_CANTRENAME, "H5E_CANTRENAME_g");
define_native_type!(H5E_CANTRESET, "H5E_CANTRESET_g");
define_native_type!(H5E_CANTRESIZE, "H5E_CANTRESIZE_g");
define_native_type!(H5E_CANTRESTORE, "H5E_CANTRESTORE_g");
define_native_type!(H5E_CANTREVIVE, "H5E_CANTREVIVE_g");
define_native_type!(H5E_CANTSELECT, "H5E_CANTSELECT_g");
define_native_type!(H5E_CANTSERIALIZE, "H5E_CANTSERIALIZE_g");
define_native_type!(H5E_CANTSET, "H5E_CANTSET_g");
define_native_type!(H5E_CANTSHRINK, "H5E_CANTSHRINK_g");
define_native_type!(H5E_CANTSORT, "H5E_CANTSORT_g");
define_native_type!(H5E_CANTSPLIT, "H5E_CANTSPLIT_g");
define_native_type!(H5E_CANTSWAP, "H5E_CANTSWAP_g");
define_native_type!(H5E_CANTUNLOCK, "H5E_CANTUNLOCK_g");
define_native_type!(H5E_CANTUNPIN, "H5E_CANTUNPIN_g");
define_native_type!(H5E_CANTUNPROTECT, "H5E_CANTUNPROTECT_g");
define_native_type!(H5E_CANTUPDATE, "H5E_CANTUPDATE_g");
define_native_type!(H5E_CLOSEERROR, "H5E_CLOSEERROR_g");
define_native_type!(H5E_COMPLEN, "H5E_COMPLEN_g");
define_native_type!(H5E_DUPCLASS, "H5E_DUPCLASS_g");
define_native_type!(H5E_EXISTS, "H5E_EXISTS_g");
define_native_type!(H5E_FCNTL, "H5E_FCNTL_g");
define_native_type!(H5E_FILEEXISTS, "H5E_FILEEXISTS_g");
define_native_type!(H5E_FILEOPEN, "H5E_FILEOPEN_g");
define_native_type!(H5E_LINKCOUNT, "H5E_LINKCOUNT_g");
define_native_type!(H5E_MOUNT, "H5E_MOUNT_g");
define_native_type!(H5E_MPI, "H5E_MPI_g");
define_native_type!(H5E_MPIERRSTR, "H5E_MPIERRSTR_g");
define_native_type!(H5E_NLINKS, "H5E_NLINKS_g");
define_native_type!(H5E_NOENCODER, "H5E_NOENCODER_g");
define_native_type!(H5E_NOFILTER, "H5E_NOFILTER_g");
define_native_type!(H5E_NOIDS, "H5E_NOIDS_g");
define_native_type!(H5E_NOSPACE, "H5E_NOSPACE_g");
define_native_type!(H5E_NOTCACHED, "H5E_NOTCACHED_g");
define_native_type!(H5E_NOTFOUND, "H5E_NOTFOUND_g");
define_native_type!(H5E_NOTHDF5, "H5E_NOTHDF5_g");
define_native_type!(H5E_NOTREGISTERED, "H5E_NOTREGISTERED_g");
define_native_type!(H5E_OBJOPEN, "H5E_OBJOPEN_g");
define_native_type!(H5E_OPENERROR, "H5E_OPENERROR_g");
define_native_type!(H5E_OVERFLOW, "H5E_OVERFLOW_g");
define_native_type!(H5E_PROTECT, "H5E_PROTECT_g");
define_native_type!(H5E_READERROR, "H5E_READERROR_g");
define_native_type!(H5E_SEEKERROR, "H5E_SEEKERROR_g");
define_native_type!(H5E_SETDISALLOWED, "H5E_SETDISALLOWED_g");
define_native_type!(H5E_SETLOCAL, "H5E_SETLOCAL_g");
define_native_type!(H5E_SYSERRSTR, "H5E_SYSERRSTR_g");
define_native_type!(H5E_SYSTEM, "H5E_SYSTEM_g");
define_native_type!(H5E_TRAVERSE, "H5E_TRAVERSE_g");
define_native_type!(H5E_TRUNCATED, "H5E_TRUNCATED_g");
define_native_type!(H5E_UNINITIALIZED, "H5E_UNINITIALIZED_g");
define_native_type!(H5E_UNSUPPORTED, "H5E_UNSUPPORTED_g");
define_native_type!(H5E_VERSION, "H5E_VERSION_g");
define_native_type!(H5E_WRITEERROR, "H5E_WRITEERROR_g");

// =============================================================================
// Property list class and default IDs (loaded at runtime)
// =============================================================================

// Property list classes (always use _ID_g suffix - the _g symbols are internal and contain different values)
define_native_type!(H5P_CLS_ROOT, "H5P_CLS_ROOT_ID_g");
define_native_type!(H5P_CLS_OBJECT_CREATE, "H5P_CLS_OBJECT_CREATE_ID_g");
define_native_type!(H5P_CLS_FILE_CREATE, "H5P_CLS_FILE_CREATE_ID_g");
define_native_type!(H5P_CLS_FILE_ACCESS, "H5P_CLS_FILE_ACCESS_ID_g");
define_native_type!(H5P_CLS_DATASET_CREATE, "H5P_CLS_DATASET_CREATE_ID_g");
define_native_type!(H5P_CLS_DATASET_ACCESS, "H5P_CLS_DATASET_ACCESS_ID_g");
define_native_type!(H5P_CLS_DATASET_XFER, "H5P_CLS_DATASET_XFER_ID_g");
define_native_type!(H5P_CLS_FILE_MOUNT, "H5P_CLS_FILE_MOUNT_ID_g");
define_native_type!(H5P_CLS_GROUP_CREATE, "H5P_CLS_GROUP_CREATE_ID_g");
define_native_type!(H5P_CLS_GROUP_ACCESS, "H5P_CLS_GROUP_ACCESS_ID_g");
define_native_type!(H5P_CLS_DATATYPE_CREATE, "H5P_CLS_DATATYPE_CREATE_ID_g");
define_native_type!(H5P_CLS_DATATYPE_ACCESS, "H5P_CLS_DATATYPE_ACCESS_ID_g");
define_native_type!(H5P_CLS_STRING_CREATE, "H5P_CLS_STRING_CREATE_ID_g");
define_native_type!(H5P_CLS_ATTRIBUTE_CREATE, "H5P_CLS_ATTRIBUTE_CREATE_ID_g");
define_native_type!(H5P_CLS_OBJECT_COPY, "H5P_CLS_OBJECT_COPY_ID_g");
define_native_type!(H5P_CLS_LINK_CREATE, "H5P_CLS_LINK_CREATE_ID_g");
define_native_type!(H5P_CLS_LINK_ACCESS, "H5P_CLS_LINK_ACCESS_ID_g");

// Default property lists (always use _ID_g suffix - present in all HDF5 versions)
define_native_type!(H5P_LST_FILE_CREATE, "H5P_LST_FILE_CREATE_ID_g");
define_native_type!(H5P_LST_FILE_ACCESS, "H5P_LST_FILE_ACCESS_ID_g");
define_native_type!(H5P_LST_DATASET_CREATE, "H5P_LST_DATASET_CREATE_ID_g");
define_native_type!(H5P_LST_DATASET_ACCESS, "H5P_LST_DATASET_ACCESS_ID_g");
define_native_type!(H5P_LST_DATASET_XFER, "H5P_LST_DATASET_XFER_ID_g");
define_native_type!(H5P_LST_FILE_MOUNT, "H5P_LST_FILE_MOUNT_ID_g");
define_native_type!(H5P_LST_GROUP_CREATE, "H5P_LST_GROUP_CREATE_ID_g");
define_native_type!(H5P_LST_GROUP_ACCESS, "H5P_LST_GROUP_ACCESS_ID_g");
define_native_type!(H5P_LST_DATATYPE_CREATE, "H5P_LST_DATATYPE_CREATE_ID_g");
define_native_type!(H5P_LST_DATATYPE_ACCESS, "H5P_LST_DATATYPE_ACCESS_ID_g");
define_native_type!(H5P_LST_ATTRIBUTE_CREATE, "H5P_LST_ATTRIBUTE_CREATE_ID_g");
define_native_type!(H5P_LST_OBJECT_COPY, "H5P_LST_OBJECT_COPY_ID_g");
define_native_type!(H5P_LST_LINK_CREATE, "H5P_LST_LINK_CREATE_ID_g");
define_native_type!(H5P_LST_LINK_ACCESS, "H5P_LST_LINK_ACCESS_ID_g");

#[cfg(test)]
mod tests;
