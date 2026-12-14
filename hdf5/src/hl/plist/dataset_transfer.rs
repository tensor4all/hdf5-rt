//! Dataset transfer properties (DXPL).
//!
//! Provides [`DatasetTransfer`] and [`DatasetTransferBuilder`] wrapping HDF5's
//! `H5P_DATASET_XFER` property list class, including MPI-I/O transfer mode
//! configuration ([`MpioTransferMode`]: collective vs. independent) and the
//! status of the last transfer ([`MpioActualTransferMode`],
//! [`MpioNoCollectiveCause`]).
//!
//! Everything MPI-I/O related is resolved at runtime: the same code runs on a
//! serial HDF5 (where the calls return an error) and on a parallel one.

use std::fmt::{self, Debug};
use std::ops::Deref;

use crate::globals::H5P_DATASET_XFER;
use crate::internal_prelude::*;
use crate::sys::h5d::{H5D_mpio_actual_io_mode_t, H5D_mpio_no_collective_cause_t};
use crate::sys::h5fd::H5FD_mpio_xfer_t;
use crate::sys::h5p::{
    H5Pcreate, H5Pget_dxpl_mpio, H5Pget_mpio_actual_io_mode, H5Pget_mpio_no_collective_cause,
    H5Pset_dxpl_mpio,
};

/// MPI-I/O dataset transfer mode (`H5FD_mpio_xfer_t`).
///
/// # Collective Contract
///
/// - [`Independent`](Self::Independent) (`H5FD_MPIO_INDEPENDENT`) applies **only**
///   to raw dataset payload transfers (`H5Dread` / `H5Dwrite`). HDF5 metadata
///   operations (file open/create/close, dataset creation, extent changes, chunk
///   allocation) remain collective across all ranks in the file's communicator.
/// - [`Collective`](Self::Collective) (`H5FD_MPIO_COLLECTIVE`) requires every rank
///   in the file's communicator to enter `H5Dread` / `H5Dwrite` together, including
///   ranks selecting `0` elements on a non-empty dataset (via `H5S_SEL_NONE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MpioTransferMode {
    /// Independent I/O (`H5FD_MPIO_INDEPENDENT`, HDF5 default).
    #[default]
    Independent,
    /// Collective I/O (`H5FD_MPIO_COLLECTIVE`).
    Collective,
}

impl From<H5FD_mpio_xfer_t> for MpioTransferMode {
    fn from(mode: H5FD_mpio_xfer_t) -> Self {
        match mode {
            H5FD_mpio_xfer_t::H5FD_MPIO_COLLECTIVE => Self::Collective,
            H5FD_mpio_xfer_t::H5FD_MPIO_INDEPENDENT => Self::Independent,
        }
    }
}

impl From<MpioTransferMode> for H5FD_mpio_xfer_t {
    fn from(mode: MpioTransferMode) -> Self {
        match mode {
            MpioTransferMode::Collective => Self::H5FD_MPIO_COLLECTIVE,
            MpioTransferMode::Independent => Self::H5FD_MPIO_INDEPENDENT,
        }
    }
}

/// How HDF5 actually did the last transfer (`H5D_mpio_actual_io_mode_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MpioActualTransferMode {
    /// The transfer was not collective.
    NoCollective,
    /// A chunked dataset was transferred independently by each rank.
    ChunkIndependent,
    /// A chunked dataset was transferred collectively.
    ChunkCollective,
    /// A chunked dataset was transferred with a mix of independent and collective I/O.
    ChunkMixed,
    /// A contiguous dataset was transferred collectively.
    ContiguousCollective,
}

impl From<H5D_mpio_actual_io_mode_t> for MpioActualTransferMode {
    fn from(mode: H5D_mpio_actual_io_mode_t) -> Self {
        match mode {
            H5D_mpio_actual_io_mode_t::H5D_MPIO_NO_COLLECTIVE => Self::NoCollective,
            H5D_mpio_actual_io_mode_t::H5D_MPIO_CHUNK_INDEPENDENT => Self::ChunkIndependent,
            H5D_mpio_actual_io_mode_t::H5D_MPIO_CHUNK_COLLECTIVE => Self::ChunkCollective,
            H5D_mpio_actual_io_mode_t::H5D_MPIO_CHUNK_MIXED => Self::ChunkMixed,
            H5D_mpio_actual_io_mode_t::H5D_MPIO_CONTIGUOUS_COLLECTIVE => Self::ContiguousCollective,
        }
    }
}

bitflags::bitflags! {
    /// Why the last transfer was not collective (`H5D_mpio_no_collective_cause_t`).
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    pub struct MpioNoCollectiveCause: u32 {
        /// The transfer was collective.
        const Collective = H5D_mpio_no_collective_cause_t::H5D_MPIO_COLLECTIVE as u32;
        /// The dataset transfer property list asked for independent I/O.
        const SetIndependent = H5D_mpio_no_collective_cause_t::H5D_MPIO_SET_INDEPENDENT as u32;
        /// The transfer needed a datatype conversion.
        const DatatypeConversion =
            H5D_mpio_no_collective_cause_t::H5D_MPIO_DATATYPE_CONVERSION as u32;
        /// The transfer needed a data transform.
        const DataTransforms = H5D_mpio_no_collective_cause_t::H5D_MPIO_DATA_TRANSFORMS as u32;
        /// The library was built without MPI optimized types (`HDF5_MPI_OPT_TYPES`).
        const OptTypesEnvVarDisabled =
            H5D_mpio_no_collective_cause_t::H5D_MPIO_MPI_OPT_TYPES_ENV_VAR_DISABLED as u32;
        /// The dataspaces were neither simple nor scalar.
        const NotSimpleOrScalarDataspaces =
            H5D_mpio_no_collective_cause_t::H5D_MPIO_NOT_SIMPLE_OR_SCALAR_DATASPACES as u32;
        /// The dataset was neither contiguous nor chunked.
        const NotContiguousOrChunkedDataset =
            H5D_mpio_no_collective_cause_t::H5D_MPIO_NOT_CONTIGUOUS_OR_CHUNKED_DATASET as u32;
        /// Parallel filtered writes are disabled.
        const ParallelFilteredWritesDisabled =
            H5D_mpio_no_collective_cause_t::H5D_MPIO_PARALLEL_FILTERED_WRITES_DISABLED as u32;
        /// HDF5 hit an error while checking whether the transfer could be collective.
        const ErrorWhileCheckingCollectivePossible =
            H5D_mpio_no_collective_cause_t::H5D_MPIO_ERROR_WHILE_CHECKING_COLLECTIVE_POSSIBLE
                as u32;
        /// The transfer had no selection to do I/O on.
        const NoSelectionIO = H5D_mpio_no_collective_cause_t::H5D_MPIO_NO_SELECTION_IO as u32;
    }
}

/// The local and global causes for why the last transfer was not collective.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MpioNoCollectiveCauseCombined {
    /// Causes seen by this rank.
    pub local: MpioNoCollectiveCause,
    /// Causes seen by all ranks.
    pub global: MpioNoCollectiveCause,
}

/// Dataset transfer property list (`H5P_DATASET_XFER`).
///
/// Passing a `DatasetTransfer` to [`Reader::dxpl`](crate::Reader::dxpl) or
/// [`Writer::dxpl`](crate::Writer::dxpl) never mutates the caller's property list:
/// dataset reads copy the property list internally before installing the libc
/// variable-length memory manager, and writes copy it before calling HDF5.
/// [`Writer::transfer`](crate::Writer::transfer) passes the list through instead,
/// so HDF5 records the transfer status that [`actual_io_mode`](Self::actual_io_mode)
/// and [`no_collective_cause`](Self::no_collective_cause) report.
#[repr(transparent)]
pub struct DatasetTransfer(Handle);

impl ObjectClass for DatasetTransfer {
    const NAME: &'static str = "dataset transfer property list";
    const VALID_TYPES: &'static [H5I_type_t] = &[H5I_GENPROP_LST];

    fn from_handle(handle: Handle) -> Self {
        Self(handle)
    }

    fn handle(&self) -> &Handle {
        &self.0
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.is_class(PropertyListClass::DataTransfer),
            "expected dataset transfer property list, got {:?}",
            self.class()
        );
        Ok(())
    }
}

impl Debug for DatasetTransfer {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut formatter = f.debug_struct("DatasetTransfer");
        if crate::sys::has_mpio() {
            formatter.field("mpio_xfer_mode", &self.get_mpio_xfer_mode().ok());
        }
        formatter.finish()
    }
}

impl Deref for DatasetTransfer {
    type Target = PropertyList;

    fn deref(&self) -> &PropertyList {
        unsafe { self.transmute() }
    }
}

impl PartialEq for DatasetTransfer {
    fn eq(&self, other: &Self) -> bool {
        <PropertyList as PartialEq>::eq(self, other)
    }
}

impl Eq for DatasetTransfer {}

impl Clone for DatasetTransfer {
    fn clone(&self) -> Self {
        unsafe { self.deref().clone().cast_unchecked() }
    }
}

/// Builder used to create a [`DatasetTransfer`] property list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DatasetTransferBuilder {
    mpio_xfer_mode: Option<MpioTransferMode>,
}

impl DatasetTransferBuilder {
    /// Creates a new dataset transfer property list builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new builder initialized from an existing [`DatasetTransfer`] property list.
    pub fn from_plist(plist: &DatasetTransfer) -> Result<Self> {
        let mut builder = Self::default();
        if crate::sys::has_mpio() {
            builder.mpio_xfer_mode(plist.get_mpio_xfer_mode()?);
        }
        Ok(builder)
    }

    /// Sets the MPI-I/O transfer mode (`H5FD_MPIO_COLLECTIVE` or `H5FD_MPIO_INDEPENDENT`).
    pub fn mpio_xfer_mode(&mut self, mode: MpioTransferMode) -> &mut Self {
        self.mpio_xfer_mode = Some(mode);
        self
    }

    /// Alias for [`mpio_xfer_mode`](Self::mpio_xfer_mode), the upstream spelling.
    pub fn mpio(&mut self, mode: MpioTransferMode) -> &mut Self {
        self.mpio_xfer_mode(mode)
    }

    /// Convenience shorthand for `self.mpio_xfer_mode(MpioTransferMode::Collective)`.
    pub fn collective(&mut self) -> &mut Self {
        self.mpio_xfer_mode(MpioTransferMode::Collective)
    }

    /// Convenience shorthand for `self.mpio_xfer_mode(MpioTransferMode::Independent)`.
    pub fn independent(&mut self) -> &mut Self {
        self.mpio_xfer_mode(MpioTransferMode::Independent)
    }

    fn populate_plist(&self, id: hid_t) -> Result<()> {
        if let Some(mode) = self.mpio_xfer_mode {
            crate::sys::require_latched_mpio()?;
            h5lock!({
                let rc = H5Pset_dxpl_mpio(id, mode.into()).ok_or_else(|| {
                    Error::Internal(
                        "H5Pset_dxpl_mpio is unavailable on the loaded HDF5 library".to_owned(),
                    )
                })?;
                h5check(rc)?;
                Ok::<(), Error>(())
            })?;
        }
        Ok(())
    }

    /// Copies the builder settings into an existing [`DatasetTransfer`] property list.
    pub fn apply(&self, plist: &mut DatasetTransfer) -> Result<()> {
        h5lock!(self.populate_plist(plist.id()))
    }

    /// Constructs a new [`DatasetTransfer`] property list.
    pub fn finish(&self) -> Result<DatasetTransfer> {
        h5lock!({
            let mut plist = DatasetTransfer::try_new()?;
            self.apply(&mut plist).map(|()| plist)
        })
    }
}

impl DatasetTransfer {
    /// Creates a new default dataset transfer property list.
    pub fn try_new() -> Result<Self> {
        Self::from_id(h5try!(H5Pcreate(*H5P_DATASET_XFER)))
    }

    /// Creates an independent deep copy of the property list (via `H5Pcopy`).
    pub fn copy(&self) -> Result<Self> {
        Ok(unsafe { self.deref().copy()?.cast_unchecked() })
    }

    /// Creates a new [`DatasetTransferBuilder`].
    pub fn build() -> DatasetTransferBuilder {
        DatasetTransferBuilder::new()
    }

    /// Queries the MPI-I/O dataset transfer mode via `H5Pget_dxpl_mpio`.
    ///
    /// # Errors
    ///
    /// Returns an error if the loaded HDF5 library does not support MPIO or if
    /// `H5Pget_dxpl_mpio` fails.
    pub fn get_mpio_xfer_mode(&self) -> Result<MpioTransferMode> {
        h5lock!({
            crate::sys::require_latched_mpio()?;
            let mut mode = H5FD_mpio_xfer_t::H5FD_MPIO_INDEPENDENT;
            let rc = H5Pget_dxpl_mpio(self.id(), &mut mode).ok_or_else(|| {
                Error::Internal(
                    "H5Pget_dxpl_mpio is unavailable on the loaded HDF5 library".to_owned(),
                )
            })?;
            h5check(rc)?;
            Ok(mode.into())
        })
    }

    /// Alias for [`get_mpio_xfer_mode`](Self::get_mpio_xfer_mode).
    pub fn mpio_xfer_mode(&self) -> Result<MpioTransferMode> {
        self.get_mpio_xfer_mode()
    }

    /// Alias for [`get_mpio_xfer_mode`](Self::get_mpio_xfer_mode), the upstream spelling.
    #[doc(hidden)]
    pub fn get_mpio(&self) -> Result<MpioTransferMode> {
        self.get_mpio_xfer_mode()
    }

    /// Returns the MPI-I/O transfer mode, defaulting to [`Independent`](MpioTransferMode::Independent).
    pub fn mpio(&self) -> MpioTransferMode {
        self.get_mpio_xfer_mode().unwrap_or_default()
    }

    /// How HDF5 did the last transfer (`H5Pget_mpio_actual_io_mode`).
    ///
    /// Reads the status HDF5 records on the property list passed to `H5Dread` / `H5Dwrite`.
    /// Use [`Reader::transfer`](crate::Reader::transfer) /
    /// [`Writer::transfer`](crate::Writer::transfer) so the list sees the transfer; a list
    /// passed to `dxpl` is copied and stays untouched.
    ///
    /// # Errors
    ///
    /// Returns an error if the loaded HDF5 library does not support MPIO or if
    /// `H5Pget_mpio_actual_io_mode` is unavailable or fails.
    pub fn actual_io_mode(&self) -> Result<MpioActualTransferMode> {
        h5lock!({
            crate::sys::require_latched_mpio()?;
            let mut mode = H5D_mpio_actual_io_mode_t::H5D_MPIO_NO_COLLECTIVE;
            let rc = H5Pget_mpio_actual_io_mode(self.id(), &mut mode).ok_or_else(|| {
                Error::Internal(
                    "H5Pget_mpio_actual_io_mode is unavailable on the loaded HDF5 library"
                        .to_owned(),
                )
            })?;
            h5check(rc)?;
            Ok(mode.into())
        })
    }

    /// Why the last transfer was not collective (`H5Pget_mpio_no_collective_cause`).
    ///
    /// Returns a bitset of global and local causes.
    ///
    /// # Errors
    ///
    /// Returns an error if the loaded HDF5 library does not support MPIO or if
    /// `H5Pget_mpio_no_collective_cause` is unavailable or fails.
    pub fn no_collective_cause(&self) -> Result<MpioNoCollectiveCauseCombined> {
        h5lock!({
            crate::sys::require_latched_mpio()?;
            let (mut local, mut global) = (0u32, 0u32);
            let rc = H5Pget_mpio_no_collective_cause(self.id(), &mut local, &mut global)
                .ok_or_else(|| {
                    Error::Internal(
                        "H5Pget_mpio_no_collective_cause is unavailable on the loaded HDF5 \
                             library"
                            .to_owned(),
                    )
                })?;
            h5check(rc)?;
            Ok(MpioNoCollectiveCauseCombined {
                local: MpioNoCollectiveCause::from_bits_truncate(local),
                global: MpioNoCollectiveCause::from_bits_truncate(global),
            })
        })
    }
}
