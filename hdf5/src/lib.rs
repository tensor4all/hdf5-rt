//! HDF5 for Rust.
//!
//! This crate provides thread-safe Rust bindings and high-level wrappers for the `HDF5`
//! library API. Some of the features include:
//!
//! - Thread-safety with non-threadsafe libhdf5 builds guaranteed via reentrant mutexes.
//! - Native representation of most HDF5 types, including variable-length strings and arrays.
//! - Derive-macro for automatic mapping of user structs and enums to `HDF5` types.
//! - Multi-dimensional array reading/writing interface via `ndarray`.
//!
//! Direct low-level bindings are also available and provided in the `hdf5-sys` crate.
//!
//! Requires `HDF5` library of version 1.10.4 or later. Newer versions will enable additional
//! features of the library.
//!
//! # Optional Parallel HDF5 (MPIO) & MPI Threading / Lifetime Contract
//!
//! When using the optional `mpio` feature with a runtime-loaded parallel `libhdf5`:
//!
//! - **Pre-latch capability check**: call [`require_mpio`] / [`init_library`] *before* any
//!   other `hdf5-rt` call latches `libhdf5`. If a serial `libhdf5` was already latched or no
//!   compatible parallel `libhdf5` exists, a typed [`LibraryInitError`] is returned without
//!   silently falling back to serial.
//! - **MPI lifetime**: all MPIO calls—including FAPL configuration, file open/create/close,
//!   dataset transfers, and final `Drop` of MPIO-backed HDF5 handles—must occur strictly
//!   after `MPI_Init*` and before `MPI_Finalize`.
//! - **MPI threading**: `hdf5_rt::sync` serializes Rust calls into HDF5 via a re-entrant
//!   mutex, which does **not** satisfy `MPI_THREAD_SINGLE`, `MPI_THREAD_FUNNELED`'s
//!   main-thread requirement, or `MPI_THREAD_SERIALIZED` against MPI calls made outside
//!   `hdf5-rt`. Callers must ensure MPIO operations and final handle releases execute on
//!   an MPI-permitted thread and follow collective close ordering across ranks.
//! - **No hidden MPI in `Clone`/`Debug`**: cloning or `Debug`-formatting MPIO descriptors,
//!   `FileAccess`, or `DatasetTransfer` never invokes `MPI_Comm_dup` or `H5Pget_fapl_mpio`.

#![allow(clippy::pedantic)]
#![allow(clippy::nursery)]
#![allow(clippy::all)]
#![allow(clippy::identity_op)]
#![allow(clippy::erasing_op)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::module_name_repetitions)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::similar_names)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::cognitive_complexity)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::wildcard_imports)]
#![allow(clippy::struct_excessive_bools)]
#![allow(clippy::redundant_pub_crate)]
#![allow(clippy::unnecessary_unwrap)]
#![allow(clippy::unnecessary_wraps)]
#![allow(clippy::upper_case_acronyms)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::option_if_let_else)]
#![allow(clippy::return_self_not_must_use)]
#![cfg_attr(all(clippy, test), allow(clippy::cyclomatic_complexity))]
#![cfg_attr(not(test), allow(dead_code))]
// To build docs locally:
// RUSTDOCFLAGS="--cfg docsrs" cargo +nightly doc --features blosc,lzf
#![cfg_attr(docsrs, feature(doc_cfg))]
#![allow(unsafe_op_in_unsafe_fn)]

mod export {
    pub use crate::{
        class::from_id,
        dim::{Dimension, Ix},
        error::{silence_errors, Error, ErrorFrame, ErrorStack, ExpandedErrorStack, Result},
        error_codes::{MajorErrorCode, MinorErrorCode},
        hl::extents::{Extent, Extents, SimpleExtents},
        hl::selection::{Hyperslab, Selection, SliceOrIndex},
        hl::{
            references::{ObjectReference, ObjectReference1, ReferencedObject},
            AttrInfo, Attribute, AttributeBuilder, AttributeBuilderData, AttributeBuilderEmpty,
            AttributeBuilderEmptyShape, ByteReader, CommittedDatatype, Container, Conversion,
            Dataset, DatasetBuilder, DatasetBuilderData, DatasetBuilderEmpty,
            DatasetBuilderEmptyShape, DatasetType, Dataspace, Datatype, File, FileBuilder, Group,
            GroupBuilder, GroupInfo, GroupStorageType, IndexType, IterationCursor, IterationOrder,
            LinkInfo, LinkType, Location, LocationInfo, LocationToken, LocationType, Object,
            OpenMode, PropertyList, Reader, Writer,
        },
        sys::{
            has_mpio, init_library, library_info, require_mpio, require_mpio_with_family,
            CandidateAttempt, CandidateRejection, LibraryInfo, LibraryInitError,
            LibraryInitOptions, MpiFamily, MpiHandleAbi, MpioCapability, MpioDriverIdSymbol,
            MpioUnavailableReason, RawMpiComm, RawMpiInfo,
        },
    };

    #[cfg(feature = "1.10.0")]
    pub use crate::hl::FreeSection;

    // ObjectReference2 requires HDF5 1.12.1+, which the runtime loader reports at runtime;
    // the minimum supported library (1.10.4) still exports the underlying entry points.
    pub use crate::hl::references::ObjectReference2;

    #[doc(hidden)]
    pub use crate::error::h5check;

    pub use hdf5_types::H5Type;

    /// Base types and interfaces for creating compound data types.
    pub mod types {
        pub use hdf5_types::*;
    }

    /// Multi-dimensional datasets.
    pub mod dataset {
        pub use crate::hl::chunks::ChunkInfo;
        // NOTE: ChunkInfoRef is not available in runtime-loading mode (requires H5Dchunk_iter)
        pub use crate::hl::dataset::{Chunk, Dataset, DatasetBuilder};
        pub use crate::hl::plist::dataset_access::*;
        pub use crate::hl::plist::dataset_create::*;
        pub use crate::hl::plist::dataset_transfer::*;
    }

    /// Datatype objects for defining the layout of a data element.
    pub mod datatype {
        pub use crate::hl::committed_datatype::CommittedDatatype;
        pub use crate::hl::datatype::{
            BitfieldLayout, BitfieldLayoutBuilder, ByteOrder, CompoundMember, Conversion, Datatype,
            EncodedEnumVariant, EnumVariant, FloatLayout, FloatLayoutBuilder, IntegerLayout,
            IntegerLayoutBuilder, Normalization, Padding, StringPadding,
        };
    }

    /// HDF5 file objects.
    pub mod file {
        #[cfg(feature = "1.10.0")]
        pub use crate::hl::file::FreeSection;
        pub use crate::hl::file::{File, FileBuilder, OpenMode};
        pub use crate::hl::plist::file_access::*;
        pub use crate::hl::plist::file_create::*;
    }

    /// Property list objects.
    pub mod plist {
        pub use crate::hl::plist::attribute_create::{
            AttributeCreate, AttributeCreateBuilder, CharEncoding,
        };
        pub use crate::hl::plist::dataset_access::{DatasetAccess, DatasetAccessBuilder};
        pub use crate::hl::plist::dataset_create::{DatasetCreate, DatasetCreateBuilder};
        pub use crate::hl::plist::dataset_transfer::{
            DatasetTransfer, DatasetTransferBuilder, MpioActualTransferMode, MpioNoCollectiveCause,
            MpioNoCollectiveCauseCombined, MpioTransferMode,
        };
        pub use crate::hl::plist::file_access::{FileAccess, FileAccessBuilder};
        pub use crate::hl::plist::file_create::{FileCreate, FileCreateBuilder};
        pub use crate::hl::plist::group_create::{GroupCreate, GroupCreateBuilder};
        pub use crate::hl::plist::link_create::{LinkCreate, LinkCreateBuilder};
        pub use crate::hl::plist::object_copy::{ObjectCopy, ObjectCopyBuilder};
        pub use crate::hl::plist::{PropertyList, PropertyListClass};

        /// Attribute creation property lists.
        pub mod attribute_create {
            pub use crate::hl::plist::attribute_create::*;
        }
        /// Dataset access property lists.
        pub mod dataset_access {
            pub use crate::hl::plist::dataset_access::*;
        }
        /// Dataset creation property lists.
        pub mod dataset_create {
            pub use crate::hl::plist::dataset_create::*;
        }
        /// Dataset transfer property lists.
        pub mod dataset_transfer {
            pub use crate::hl::plist::dataset_transfer::*;
        }
        /// File access property lists.
        pub mod file_access {
            pub use crate::hl::plist::file_access::*;
        }
        /// File creation property lists.
        pub mod file_create {
            pub use crate::hl::plist::file_create::*;
        }
        /// Group creation property lists.
        pub mod group_create {
            pub use crate::hl::plist::group_create::*;
        }
        /// Link creation property lists.
        pub mod link_create {
            pub use crate::hl::plist::link_create::*;
        }
    }

    /// Filters for data compression and validation during file I/O.
    pub mod filters {
        pub use crate::hl::filters::*;
    }
}

pub use crate::export::*;

// Low-level FFI abstraction layer (for future runtime-loading support)
#[doc(hidden)]
pub mod sys;

#[macro_use]
mod macros;
#[macro_use]
mod class;

mod dim;
mod error;
mod error_codes;
#[doc(hidden)]
pub mod globals;
mod handle;
#[doc(hidden)]
pub mod sync;
mod util;

mod hl;

mod internal_prelude {
    pub use libc::size_t;
    #[allow(unused_imports)]
    pub use std::os::raw::{c_char, c_double, c_int, c_long, c_uint, c_void};

    pub use crate::sys::{
        h5::{haddr_t, hbool_t, herr_t, hsize_t},
        h5i::H5I_type_t::{self, *},
        h5i::{hid_t, H5I_INVALID_HID},
        h5p::H5P_DEFAULT,
        h5s::H5S_ALL,
    };

    pub use crate::{
        class::ObjectClass,
        dim::Dimension,
        error::h5check,
        export::*,
        handle::Handle,
        hl::plist::PropertyListClass,
        sync::sync,
        util::{
            get_h5_str, h5_free_memory, string_from_cstr, string_from_fixed_bytes,
            string_to_fixed_bytes, to_cstring,
        },
    };

    #[cfg(test)]
    pub use crate::test::{with_tmp_dir, with_tmp_file, with_tmp_path};
}

#[cfg(test)]
pub mod test;

/// Returns the runtime version of the HDF5 library.
pub fn library_version() -> (u8, u8, u8) {
    use self::internal_prelude::c_uint;
    use crate::sys::h5::H5get_libversion;
    let mut v: (c_uint, c_uint, c_uint) = (0, 0, 0);
    h5call!(H5get_libversion(&mut v.0, &mut v.1, &mut v.2))
        .map(|_| (v.0 as _, v.1 as _, v.2 as _))
        .unwrap_or((0, 0, 0))
}

/// Returns true if the HDF5 library is threadsafe.
pub fn is_library_threadsafe() -> bool {
    use self::internal_prelude::hbool_t;
    use crate::sys::h5::H5is_library_threadsafe;
    let mut ts: hbool_t = 0;
    h5call!(H5is_library_threadsafe(&mut ts)).map(|_| ts > 0).unwrap_or(false)
}

/// HDF5 library version (minimum required version for runtime-loading mode).
pub const HDF5_VERSION: crate::sys::Version = crate::sys::HDF5_VERSION;

#[cfg(test)]
pub mod tests;
