use std::fmt::{self, Debug};
use std::ops::Deref;
use std::ptr;

use crate::sys::h5s::H5Sencode;

use crate::sys::h5::hssize_t;
use crate::sys::h5s::{
    H5S_class_t, H5Scopy, H5Screate, H5Screate_simple, H5Sdecode, H5Sget_select_npoints,
    H5Sget_simple_extent_dims, H5Sget_simple_extent_ndims, H5Sget_simple_extent_npoints,
    H5Sget_simple_extent_type, H5Sselect_none, H5Sselect_valid, H5S_UNLIMITED,
};

use crate::hl::extents::{Extent, Extents, Ix};
use crate::hl::selection::RawSelection;
use crate::internal_prelude::*;

/// Represents the HDF5 dataspace object.
#[repr(transparent)]
#[derive(Clone)]
pub struct Dataspace(Handle);

impl ObjectClass for Dataspace {
    const NAME: &'static str = "dataspace";
    const VALID_TYPES: &'static [H5I_type_t] = &[H5I_DATASPACE];

    fn from_handle(handle: Handle) -> Self {
        Self(handle)
    }

    fn handle(&self) -> &Handle {
        &self.0
    }

    fn short_repr(&self) -> Option<String> {
        if let Ok(e) = self.extents() {
            Some(format!("{e}"))
        } else {
            Some("(invalid)".into())
        }
    }
}

impl Debug for Dataspace {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.debug_fmt(f)
    }
}

impl Deref for Dataspace {
    type Target = Object;

    fn deref(&self) -> &Object {
        unsafe { self.transmute() }
    }
}

unsafe fn get_shape(space_id: hid_t) -> Result<Vec<Ix>> {
    let ndim = h5check(H5Sget_simple_extent_ndims(space_id))? as usize;
    let mut dims = vec![0; ndim];
    h5check(H5Sget_simple_extent_dims(space_id, dims.as_mut_ptr(), ptr::null_mut()))?;
    Ok(dims.into_iter().map(|x| x as _).collect())
}

unsafe fn get_simple_extents(space_id: hid_t) -> Result<SimpleExtents> {
    let ndim = h5check(H5Sget_simple_extent_ndims(space_id))? as usize;
    let (mut dims, mut maxdims) = (vec![0; ndim], vec![0; ndim]);
    h5check(H5Sget_simple_extent_dims(space_id, dims.as_mut_ptr(), maxdims.as_mut_ptr()))?;
    let mut extents = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let (dim, max) = (dims[i] as _, maxdims[i]);
        let max = if max == H5S_UNLIMITED { None } else { Some(max as _) };
        extents.push(Extent::new(dim, max));
    }
    Ok(SimpleExtents::from_vec(extents))
}

/// Checked conversion of a raw `H5Sget_select_npoints` / `H5Sget_simple_extent_npoints`
/// return value (`hssize_t`), treating any negative code as an error rather than `0`.
pub(crate) fn checked_npoints(raw: hssize_t, fn_name: &'static str) -> Result<usize> {
    if raw < 0 {
        return Err(Error::query()
            .unwrap_or_else(|_| Error::Internal(format!("{fn_name} failed with code {raw}"))));
    }
    usize::try_from(raw)
        .map_err(|_| Error::Internal(format!("{fn_name} returned {raw}, which overflows usize")))
}

impl Dataspace {
    /// Tries to construct a `Dataspace` from the given extents.
    ///
    /// # Errors
    ///
    /// Returns an error if the extents are invalid.
    pub fn try_new<T: Into<Extents>>(extents: T) -> Result<Self> {
        Self::from_extents(&extents.into())
    }

    /// Creates a new `Dataspace` that is a copy of the current one.
    pub fn copy(&self) -> Self {
        Self::from_id(h5lock!(H5Scopy(self.id()))).unwrap_or_else(|_| Self::invalid())
    }

    /// Returns the number of dimensions in the space.
    pub fn ndim(&self) -> usize {
        h5call!(H5Sget_simple_extent_ndims(self.id())).unwrap_or(0) as _
    }

    /// Returns a vector containing the current size of each dimension.
    pub fn shape(&self) -> Vec<Ix> {
        h5lock!(get_shape(self.id())).unwrap_or_default()
    }

    /// Returns a vector containing the current maximum size (if set) of each dimension.
    pub fn maxdims(&self) -> Vec<Option<Ix>> {
        self.extents().unwrap_or(Extents::Null).maxdims()
    }

    /// Returns `true` if any dimension is resizable.
    pub fn is_resizable(&self) -> bool {
        self.maxdims().iter().any(Option::is_none)
    }

    /// Returns `true` if the extent type is null.
    pub fn is_null(&self) -> bool {
        h5lock!(H5Sget_simple_extent_type(self.id())) == H5S_class_t::H5S_NULL
    }

    /// Returns `true` if the extent type is scalar.
    pub fn is_scalar(&self) -> bool {
        h5lock!(H5Sget_simple_extent_type(self.id())) == H5S_class_t::H5S_SCALAR
    }

    /// Returns `true` if the extent type is simple.
    pub fn is_simple(&self) -> bool {
        h5lock!(H5Sget_simple_extent_type(self.id())) == H5S_class_t::H5S_SIMPLE
    }

    /// Returns `true` if the selection for the space is within the dataspace extent if the current
    /// offset is used.
    pub fn is_valid(&self) -> bool {
        h5lock!(H5Sselect_valid(self.id())) > 0
    }

    /// Returns the number of elements in the space.
    pub fn size(&self) -> usize {
        match h5lock!(H5Sget_simple_extent_type(self.id())) {
            H5S_class_t::H5S_SIMPLE => {
                h5call!(H5Sget_simple_extent_npoints(self.id())).unwrap_or(0) as _
            }
            H5S_class_t::H5S_SCALAR => 1,
            _ => 0,
        }
    }

    /// Encodes the dataspace description into a new byte vector.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying encoding call fails.
    #[allow(deprecated)]
    pub fn encode(&self) -> Result<Vec<u8>> {
        h5lock!({
            let mut len: size_t = 0;
            let fapl = crate::hl::plist::file_access::FileAccessBuilder::new().finish()?;
            h5try!(H5Sencode(self.id(), ptr::null_mut(), &mut len, fapl.id()));
            let mut buf = vec![0_u8; len];
            h5try!(H5Sencode(self.id(), buf.as_mut_ptr().cast(), &mut len, fapl.id()));
            Ok(buf)
        })
    }

    /// Tries to decode a dataspace from a byte buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer does not decode to a valid dataspace.
    pub fn decode<T>(buf: T) -> Result<Self>
    where
        T: AsRef<[u8]>,
    {
        h5lock!(Self::from_id(h5try!(H5Sdecode(buf.as_ref().as_ptr().cast()))))
    }

    fn from_extents(extents: &Extents) -> Result<Self> {
        h5lock!(Self::from_id(match extents {
            Extents::Null => H5Screate(H5S_class_t::H5S_NULL),
            Extents::Scalar => H5Screate(H5S_class_t::H5S_SCALAR),
            Extents::Simple(e) => {
                let (mut dims, mut maxdims) = (vec![], vec![]);
                for extent in e.iter() {
                    dims.push(extent.dim as _);
                    maxdims.push(extent.max.map_or(H5S_UNLIMITED, |x| x as _));
                }
                H5Screate_simple(e.ndim() as _, dims.as_ptr(), maxdims.as_ptr())
            }
        }))
    }

    /// Returns the extents of the dataspace.
    ///
    /// # Errors
    ///
    /// Returns an error if the extents type is unsupported.
    #[allow(clippy::match_wildcard_for_single_variants)]
    pub fn extents(&self) -> Result<Extents> {
        h5lock!(match H5Sget_simple_extent_type(self.id()) {
            H5S_class_t::H5S_NULL => Ok(Extents::Null),
            H5S_class_t::H5S_SCALAR => Ok(Extents::Scalar),
            H5S_class_t::H5S_SIMPLE => get_simple_extents(self.id()).map(Extents::Simple),
            extent_type => fail!("Invalid extents type: {}", extent_type as c_int),
        })
    }

    /// Returns the number of elements in the dataspace selection.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataspace handle is invalid or `H5Sget_select_npoints`
    /// returns a negative error code.
    pub fn selection_size(&self) -> Result<usize> {
        let raw = h5lock!(H5Sget_select_npoints(self.id()));
        checked_npoints(raw, "H5Sget_select_npoints")
    }

    /// Returns the total number of elements in the dataspace extent (checked).
    ///
    /// Returns `Ok(0)` for `H5S_NULL` and zero-extent simple dataspaces, `Ok(1)` for
    /// `H5S_SCALAR`, and `Err` if the dataspace handle or extent query fails.
    pub(crate) fn checked_extent_size(&self) -> Result<usize> {
        h5lock!(match H5Sget_simple_extent_type(self.id()) {
            H5S_class_t::H5S_NULL => Ok(0),
            H5S_class_t::H5S_SCALAR => Ok(1),
            H5S_class_t::H5S_SIMPLE => {
                let raw = H5Sget_simple_extent_npoints(self.id());
                checked_npoints(raw, "H5Sget_simple_extent_npoints")
            }
            extent_type => fail!("Invalid extents type: {}", extent_type as c_int),
        })
    }

    /// Returns a copy of this dataspace with an empty (`H5S_SEL_NONE`) selection.
    pub fn select_none(&self) -> Result<Self> {
        h5lock!({
            let space = Self::from_id(h5try!(H5Scopy(self.id())))?;
            h5try!(H5Sselect_none(space.id()));
            Ok(space)
        })
    }

    #[doc(hidden)]
    pub fn select_raw<S: Into<RawSelection>>(&self, raw_sel: S) -> Result<Self> {
        let raw_sel = raw_sel.into();
        sync(|| unsafe {
            let space = self.copy();
            raw_sel.apply_to_dataspace(space.id())?;
            ensure!(space.is_valid(), "Invalid selection, out of extents");
            Ok(space)
        })
    }

    /// Selects part of the dataspace and returns a new dataspace selection object.
    pub fn select<S: Into<Selection>>(&self, selection: S) -> Result<Self> {
        let raw_sel = selection.into().into_raw(self.shape())?;
        self.select_raw(raw_sel)
    }

    #[doc(hidden)]
    pub fn get_raw_selection(&self) -> Result<RawSelection> {
        sync(|| unsafe { RawSelection::extract_from_dataspace(self.id()) })
    }

    /// Returns a description of the current dataspace selection.
    pub fn get_selection(&self) -> Result<Selection> {
        let raw_sel = self.get_raw_selection()?;
        Selection::from_raw(raw_sel)
    }
}

#[cfg(test)]
mod tests;
