//! Dataset transfer properties (DXPL).
//!
//! Provides [`DatasetTransfer`] and [`DatasetTransferBuilder`] wrapping HDF5's
//! `H5P_DATASET_XFER` property list class, including MPI-I/O transfer mode
//! configuration ([`MpioTransferMode`]: collective vs. independent).

use std::fmt::{self, Debug};
use std::ops::Deref;

use crate::globals::H5P_DATASET_XFER;
use crate::internal_prelude::*;
use crate::sys::h5fd::H5FD_mpio_xfer_t;
use crate::sys::h5p::{H5Pcreate, H5Pget_dxpl_mpio, H5Pset_dxpl_mpio};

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

/// Dataset transfer property list (`H5P_DATASET_XFER`).
///
/// Passing a `DatasetTransfer` to [`Reader::dxpl`](crate::Reader::dxpl) or
/// [`Writer::dxpl`](crate::Writer::dxpl) never mutates the caller's property list:
/// dataset reads copy the property list internally before installing the libc
/// variable-length memory manager.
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
}
