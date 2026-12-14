use std::convert::TryInto;
use std::fmt::{self, Debug};
use std::io;
use std::mem;
use std::ops::Deref;
use std::ptr;

use ndarray::{Array, Array1, Array2, ArrayD, ArrayView, ArrayView1};

use crate::hl::plist::dataset_transfer::DatasetTransfer;
use crate::internal_prelude::*;
use crate::sys::h5a::{H5Aget_space, H5Aget_storage_size, H5Aget_type, H5Aread, H5Awrite};
use crate::sys::h5d::{H5Dget_space, H5Dget_storage_size, H5Dget_type, H5Dread, H5Dwrite};
use crate::sys::h5p::H5Pcreate;
use crate::sys::h5s::{
    H5S_sel_type, H5Sget_regular_hyperslab, H5Sget_select_type, H5Sget_simple_extent_dims,
    H5Sget_simple_extent_ndims, H5Sis_regular_hyperslab, H5Sselect_none,
};
use crate::sys::h5t::{
    H5T_class_t, H5Tdetect_class, H5Tget_class, H5Tget_member_type, H5Tget_nmembers, H5Tget_size,
    H5Tget_super, H5Tis_variable_str,
};

/// Classification of how a dataset slice transfer should proceed with respect to empty
/// selections and collective MPI-I/O participation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SelectionTransferPlan {
    /// The global dataset extent has 0 elements (`H5S_NULL` or a zero-sized dimension):
    /// all ranks agree the dataset is empty and skip the payload transfer consistently.
    SkipGlobalEmpty,
    /// The global dataset extent is non-empty, but this rank selected 0 elements:
    /// select `H5S_SEL_NONE` on both file and memory dataspaces and still invoke
    /// `H5Dread` / `H5Dwrite` so collective MPI-I/O transfers do not deadlock.
    ParticipateEmpty,
    /// Non-empty selection (`npoints > 0`) on a scalar (0-d) dataset.
    TransferScalar,
    /// Non-empty selection (`npoints > 0`) on a non-scalar simple dataset.
    TransferSimple { npoints: usize },
}

/// Pure classifier implementing the collective empty-selection contract.
pub(crate) fn classify_selection_transfer(
    global_extent_npoints: usize,
    selected_npoints: usize,
    is_scalar: bool,
) -> SelectionTransferPlan {
    if global_extent_npoints == 0 {
        SelectionTransferPlan::SkipGlobalEmpty
    } else if selected_npoints == 0 {
        SelectionTransferPlan::ParticipateEmpty
    } else if is_scalar {
        SelectionTransferPlan::TransferScalar
    } else {
        SelectionTransferPlan::TransferSimple { npoints: selected_npoints }
    }
}

/// Creates a valid memory dataspace with `H5S_SEL_NONE` selected (0 points) for
/// participating in collective transfers on a rank with an empty selection.
fn make_empty_memory_space() -> Result<Dataspace> {
    let mspace = Dataspace::try_new([0])?;
    h5try!(H5Sselect_none(mspace.id()));
    Ok(mspace)
}

/// Validates that `dtype` is a fixed-size, pointer-free datatype suitable for raw byte-slice
/// transfers, returning its element size in bytes.
fn ensure_fixed_size_pointer_free_dtype(dtype: &Datatype) -> Result<usize> {
    fn check_recursive(dt: &Datatype) -> Result<()> {
        let id = dt.id();
        let has_vlen = h5call!(H5Tdetect_class(id, H5T_class_t::H5T_VLEN))?;
        ensure!(
            has_vlen == 0,
            "variable-length datatypes cannot be transferred via raw byte slices"
        );
        match h5lock!(H5Tget_class(id)) {
            H5T_class_t::H5T_INTEGER
            | H5T_class_t::H5T_FLOAT
            | H5T_class_t::H5T_BITFIELD
            | H5T_class_t::H5T_OPAQUE
            | H5T_class_t::H5T_TIME
            | H5T_class_t::H5T_COMPLEX => Ok(()),
            H5T_class_t::H5T_STRING => {
                let is_vlen = h5call!(H5Tis_variable_str(id))?;
                ensure!(
                    is_vlen == 0,
                    "variable-length string datatypes cannot be transferred via raw byte slices"
                );
                Ok(())
            }
            H5T_class_t::H5T_ENUM | H5T_class_t::H5T_ARRAY => {
                let base = Datatype::from_id(h5try!(H5Tget_super(id)))?;
                check_recursive(&base)
            }
            H5T_class_t::H5T_COMPOUND => {
                let nmembers = h5call!(H5Tget_nmembers(id))? as c_uint;
                for i in 0..nmembers {
                    let member = Datatype::from_id(h5try!(H5Tget_member_type(id, i)))?;
                    check_recursive(&member)?;
                }
                Ok(())
            }
            H5T_class_t::H5T_VLEN => {
                fail!("variable-length datatypes cannot be transferred via raw byte slices")
            }
            H5T_class_t::H5T_REFERENCE => {
                fail!("reference datatypes cannot be transferred via raw byte slices")
            }
            other => fail!("unsupported datatype class for raw byte transfer: {:?}", other),
        }
    }

    check_recursive(dtype)?;
    let size = h5lock!(H5Tget_size(dtype.id())) as usize;
    ensure!(size > 0, "memory datatype has zero size");
    Ok(size)
}

/// Pure check that a regular hyperslab is a dense, contiguous 0-offset prefix of `dims`.
pub(crate) fn is_dense_zero_offset_hyperslab(
    dims: &[hsize_t],
    start: &[hsize_t],
    stride: &[hsize_t],
    count: &[hsize_t],
    block: &[hsize_t],
) -> bool {
    if dims.len() != start.len()
        || dims.len() != stride.len()
        || dims.len() != count.len()
        || dims.len() != block.len()
    {
        return false;
    }
    if dims.is_empty() {
        return true;
    }
    for (i, &dim) in dims.iter().enumerate() {
        if start[i] != 0 {
            return false;
        }
        let Some(span) = count[i].checked_mul(block[i]) else {
            return false;
        };
        if count[i] > 1 && stride[i] != block[i] {
            return false;
        }
        if i > 0 && span != dim {
            return false;
        }
        if span > dim {
            return false;
        }
    }
    true
}

/// Ensures `mspace` selects `expected_npoints` densely starting at byte offset 0 so that
/// `buf[..expected_npoints * dtype_size]` bounds all bytes accessed by HDF5.
fn ensure_dense_zero_offset_memory_space(
    mspace: &Dataspace,
    expected_npoints: usize,
) -> Result<()> {
    if expected_npoints == 0 {
        let sel_type = h5lock!(H5Sget_select_type(mspace.id()));
        ensure!(
            sel_type == H5S_sel_type::H5S_SEL_NONE || mspace.is_null(),
            "empty byte transfer requires H5S_SEL_NONE memory selection, got {:?}",
            sel_type
        );
        return Ok(());
    }

    let sel_type = h5lock!(H5Sget_select_type(mspace.id()));
    match sel_type {
        H5S_sel_type::H5S_SEL_ALL => {
            let extent = mspace.checked_extent_size()?;
            ensure!(
                extent == expected_npoints,
                "memory dataspace extent ({}) != selected element count ({})",
                extent,
                expected_npoints
            );
            Ok(())
        }
        H5S_sel_type::H5S_SEL_HYPERSLABS => {
            let is_reg = h5call!(H5Sis_regular_hyperslab(mspace.id()))?;
            ensure!(
                is_reg > 0,
                "non-regular hyperslab memory selections are not supported in safe raw byte transfers"
            );
            let ndim = h5call!(H5Sget_simple_extent_ndims(mspace.id()))? as usize;
            let mut dims = vec![0; ndim];
            h5try!(H5Sget_simple_extent_dims(mspace.id(), dims.as_mut_ptr(), ptr::null_mut()));
            let mut start = vec![0; ndim];
            let mut stride = vec![0; ndim];
            let mut count = vec![0; ndim];
            let mut block = vec![0; ndim];
            h5try!(H5Sget_regular_hyperslab(
                mspace.id(),
                start.as_mut_ptr(),
                stride.as_mut_ptr(),
                count.as_mut_ptr(),
                block.as_mut_ptr(),
            ));
            ensure!(
                is_dense_zero_offset_hyperslab(&dims, &start, &stride, &count, &block),
                "non-dense or non-zero-offset memory selections are not supported in safe raw byte transfers"
            );
            Ok(())
        }
        _ => fail!(
            "only dense 0-offset memory selections (H5S_SEL_ALL, dense 0-offset regular hyperslab, or H5S_SEL_NONE) are supported in safe raw byte transfers, got {:?}",
            sel_type
        ),
    }
}

/// Checks `npoints * dtype_size <= buf_len` with overflow protection.
pub(crate) fn check_byte_buffer_len(
    npoints: usize,
    dtype_size: usize,
    buf_len: usize,
) -> Result<usize> {
    let required = npoints.checked_mul(dtype_size).ok_or_else(|| {
        Error::Internal(format!(
            "byte length overflow for {npoints} elements of {dtype_size} bytes"
        ))
    })?;
    ensure!(
        buf_len >= required,
        "Buffer byte length ({}) < required byte length ({} = {} * {})",
        buf_len,
        required,
        npoints,
        dtype_size
    );
    Ok(required)
}

/// A type for reading data from a [`Container`].
#[derive(Debug)]
pub struct Reader<'a> {
    obj: &'a Container,
    conv: Conversion,
    dxpl: Option<DatasetTransfer>,
}

impl<'a> Reader<'a> {
    /// Creates a reader for a dataset/attribute.
    ///
    /// Any conversions (including hard/soft) are allowed by default.
    pub fn new(obj: &'a Container) -> Self {
        Self { obj, conv: Conversion::Soft, dxpl: None }
    }

    /// Reads datasets with the given transfer properties, e.g. a collective MPI-IO transfer.
    /// Attributes are read without them, as HDF5 takes none for an attribute.
    ///
    /// A read of an empty selection still calls into HDF5 (selecting nothing), whether or not a
    /// transfer list is set, since a collective transfer needs every rank to take part. Errors
    /// before that call (e.g. an invalid selection) are not shared between ranks: a rank failing
    /// there leaves the others waiting in the collective call.
    ///
    /// This is the upstream spelling of [`dxpl`](Self::dxpl); a read never records the transfer
    /// status on the caller's list, because the vlen allocator is installed on an internal copy.
    pub fn transfer(mut self, plist: &DatasetTransfer) -> Self {
        self.dxpl = Some(plist.clone());
        self
    }

    /// Set maximum allowed conversion level.
    pub fn conversion(mut self, conv: Conversion) -> Self {
        self.conv = conv;
        self
    }

    /// Disallow all conversions.
    pub fn no_convert(mut self) -> Self {
        self.conv = Conversion::NoOp;
        self
    }

    /// Sets the dataset transfer property list (DXPL) for dataset reads.
    ///
    /// The caller-supplied `dxpl` is **never mutated**: before each `H5Dread`, `hdf5-rt`
    /// deep-copies the property list via `H5Pcopy` and installs the libc variable-length
    /// allocator on the copy, leaving `dxpl` unmodified and preserving all MPIO transfer
    /// settings.
    pub fn dxpl(mut self, dxpl: &DatasetTransfer) -> Self {
        self.dxpl = Some(dxpl.clone());
        self
    }

    /// Builds the internal DXPL used for `H5Dread`, deep-copying any caller-supplied DXPL
    /// before installing the libc vlen allocator so caller plists are never mutated.
    fn prepare_read_dxpl(&self) -> Result<PropertyList> {
        let xfer = match self.dxpl {
            Some(ref user_dxpl) => user_dxpl.deref().copy()?,
            None => PropertyList::from_id(h5call!(H5Pcreate(*crate::globals::H5P_DATASET_XFER))?)?,
        };
        // Always use libc allocator for vlen data (HDF5 allocator not available in runtime-loading mode)
        crate::hl::plist::set_vlen_manager_libc(xfer.id())?;
        Ok(xfer)
    }

    fn read_into_buf<T: H5Type>(
        &self,
        buf: *mut T,
        fspace: Option<&Dataspace>,
        mspace: Option<&Dataspace>,
    ) -> Result<()> {
        let file_dtype = self.obj.dtype()?;
        let mem_dtype = Datatype::from_type::<T>()?;
        file_dtype.ensure_convertible(&mem_dtype, self.conv)?;
        let (obj_id, tp_id) = (self.obj.id(), mem_dtype.id());

        if self.obj.is_attr() {
            ensure!(
                self.dxpl.is_none(),
                "Dataset transfer property list (DXPL) cannot be used on attributes"
            );
            h5try!(H5Aread(obj_id, tp_id, buf.cast()));
        } else {
            let fspace_id = fspace.map_or(H5S_ALL, |f| f.id());
            let mspace_id = mspace.map_or(H5S_ALL, |m| m.id());
            let xfer = self.prepare_read_dxpl()?;
            h5try!(H5Dread(obj_id, tp_id, mspace_id, fspace_id, xfer.id(), buf.cast()));
        }
        Ok(())
    }

    /// Reads a slice of an n-dimensional array.
    /// If the dimensionality `D` has a fixed number of dimensions, it must match the dimensionality of
    /// the slice, after singleton dimensions are dropped.
    /// Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn read_slice<T, S, D>(&self, selection: S) -> Result<Array<T, D>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        ensure!(!self.obj.is_attr(), "Slicing cannot be used on attribute datasets");

        let selection = selection.try_into()?;
        let obj_space = self.obj.space()?;

        let out_shape = selection.out_shape(obj_space.shape())?;
        let out_size: Ix = out_shape.iter().product();
        let fspace = obj_space.select(selection)?;
        let fsize = fspace.selection_size()?;

        if let Some(ndim) = D::NDIM {
            let out_ndim = out_shape.len();
            ensure!(ndim == out_ndim, "Selection ndim ({}) != array ndim ({})", out_ndim, ndim);
        }
        ensure!(
            out_size == fsize,
            "Selected size mismatch: {} != {} (shouldn't happen)",
            out_size,
            fsize
        );

        let global_extent = obj_space.checked_extent_size()?;
        match classify_selection_transfer(global_extent, fsize, obj_space.is_scalar()) {
            SelectionTransferPlan::SkipGlobalEmpty => {
                Ok(ArrayD::from_shape_vec(out_shape, vec![])?.into_dimensionality()?)
            }
            SelectionTransferPlan::ParticipateEmpty => {
                let fspace_none = fspace.select_none()?;
                let mspace_none = make_empty_memory_space()?;
                let mut empty: Vec<T> = Vec::new();
                self.read_into_buf(empty.as_mut_ptr(), Some(&fspace_none), Some(&mspace_none))?;
                Ok(ArrayD::from_shape_vec(out_shape, vec![])?.into_dimensionality()?)
            }
            SelectionTransferPlan::TransferScalar => self.read(),
            SelectionTransferPlan::TransferSimple { npoints } => {
                let mspace = Dataspace::try_new(&out_shape)?;
                let mut buf = Vec::with_capacity(npoints);
                self.read_into_buf(buf.as_mut_ptr(), Some(&fspace), Some(&mspace))?;
                unsafe {
                    buf.set_len(npoints);
                };
                let arr = ArrayD::from_shape_vec(out_shape, buf)?;
                Ok(arr.into_dimensionality()?)
            }
        }
    }

    /// Reads the elements selected by `selection`, in C order, into `buf`.
    ///
    /// `buf.len()` must equal the number of selected elements (determined via checked
    /// `H5Sget_select_npoints`), otherwise an error is returned before `H5Dread`.
    ///
    /// # Collective MPI-I/O Empty-Selection Contract
    ///
    /// - When this rank selects `0` elements on a non-empty global dataset, `H5S_SEL_NONE`
    ///   is selected on both file and memory dataspaces and `H5Dread` is **still invoked**
    ///   so collective transfers do not deadlock.
    /// - When the global dataset extent is `0`, payload transfer is skipped consistently
    ///   across all ranks.
    ///
    /// Returns the number of elements read. Cannot be used on attributes.
    pub fn read_slice_into_raw<T, S>(&self, selection: S, buf: &mut [T]) -> Result<usize>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        ensure!(!self.obj.is_attr(), "Slicing cannot be used on attribute datasets");

        let selection = selection.try_into()?;
        let obj_space = self.obj.space()?;
        let fspace = obj_space.select(selection)?;
        let selected = fspace.selection_size()?;
        ensure!(
            buf.len() == selected,
            "Buffer length ({}) != selection size ({})",
            buf.len(),
            selected
        );

        let global_extent = obj_space.checked_extent_size()?;
        match classify_selection_transfer(global_extent, selected, obj_space.is_scalar()) {
            SelectionTransferPlan::SkipGlobalEmpty => Ok(0),
            SelectionTransferPlan::ParticipateEmpty => {
                let fspace_none = fspace.select_none()?;
                let mspace_none = make_empty_memory_space()?;
                self.read_into_buf(buf.as_mut_ptr(), Some(&fspace_none), Some(&mspace_none))?;
                Ok(0)
            }
            SelectionTransferPlan::TransferScalar => {
                self.read_into_buf(buf.as_mut_ptr(), None, None)?;
                Ok(selected)
            }
            SelectionTransferPlan::TransferSimple { npoints } => {
                let mspace = Dataspace::try_new([npoints])?;
                self.read_into_buf(buf.as_mut_ptr(), Some(&fspace), Some(&mspace))?;
                Ok(npoints)
            }
        }
    }

    /// Reads raw bytes from a dataset using an explicit fixed-size, pointer-free memory
    /// [`Datatype`] and explicit memory/file [`Dataspace`] selections.
    ///
    /// Validates that:
    /// 1. `mem_dtype` is fixed-size and pointer-free (rejecting `H5T_VLEN`, variable-length
    ///    strings, and references).
    /// 2. `file_space` and `mem_space` select the same element count `npoints` via checked
    ///    `H5Sget_select_npoints`.
    /// 3. `mem_space` is a dense 0-offset selection (`H5S_SEL_ALL`, dense 0-offset regular
    ///    hyperslab, or `H5S_SEL_NONE` when `npoints == 0`).
    /// 4. `npoints.checked_mul(dtype_size) <= buf.len()` (allowing `buf.is_empty()` when
    ///    `npoints == 0`).
    ///
    /// Follows the same collective empty-selection contract as
    /// [`read_slice_into_raw`](Self::read_slice_into_raw). Returns the number of bytes read.
    pub fn read_bytes_into(
        &self,
        mem_dtype: &Datatype,
        mem_space: &Dataspace,
        file_space: &Dataspace,
        buf: &mut [u8],
    ) -> Result<usize> {
        ensure!(!self.obj.is_attr(), "Raw byte transfers cannot be used on attribute datasets");

        let dtype_size = ensure_fixed_size_pointer_free_dtype(mem_dtype)?;
        let file_npoints = file_space.selection_size()?;
        let mem_npoints = mem_space.selection_size()?;
        ensure!(
            file_npoints == mem_npoints,
            "File selection size ({}) != memory selection size ({})",
            file_npoints,
            mem_npoints
        );
        ensure_dense_zero_offset_memory_space(mem_space, mem_npoints)?;
        let required_bytes = check_byte_buffer_len(mem_npoints, dtype_size, buf.len())?;

        let file_dtype = self.obj.dtype()?;
        file_dtype.ensure_convertible(mem_dtype, self.conv)?;

        let obj_space = self.obj.space()?;
        let global_extent = obj_space.checked_extent_size()?;
        match classify_selection_transfer(global_extent, file_npoints, obj_space.is_scalar()) {
            SelectionTransferPlan::SkipGlobalEmpty => Ok(0),
            SelectionTransferPlan::ParticipateEmpty => {
                let fspace_none = file_space.select_none()?;
                let mspace_none = mem_space.select_none()?;
                let xfer = self.prepare_read_dxpl()?;
                h5try!(H5Dread(
                    self.obj.id(),
                    mem_dtype.id(),
                    mspace_none.id(),
                    fspace_none.id(),
                    xfer.id(),
                    buf.as_mut_ptr().cast()
                ));
                Ok(0)
            }
            SelectionTransferPlan::TransferScalar
            | SelectionTransferPlan::TransferSimple { .. } => {
                let xfer = self.prepare_read_dxpl()?;
                h5try!(H5Dread(
                    self.obj.id(),
                    mem_dtype.id(),
                    mem_space.id(),
                    file_space.id(),
                    xfer.id(),
                    buf.as_mut_ptr().cast()
                ));
                Ok(required_bytes)
            }
        }
    }

    /// Reads a dataset/attribute into an n-dimensional array.
    ///
    /// If the array has a fixed number of dimensions, it must match the dimensionality
    /// of the dataset/attribute.
    pub fn read<T: H5Type, D: ndarray::Dimension>(&self) -> Result<Array<T, D>> {
        let shape = self.obj.get_shape()?;
        if let Some(ndim) = D::NDIM {
            let obj_ndim = shape.ndim();
            ensure!(obj_ndim == ndim, "ndim mismatch: expected {}, got {}", ndim, obj_ndim);
        }
        let vec = self.read_raw()?;
        let arr = ArrayD::from_shape_vec(shape, vec)?;
        Ok(arr.into_dimensionality()?)
    }

    /// Reads a dataset/attribute into a vector in memory order.
    pub fn read_raw<T: H5Type>(&self) -> Result<Vec<T>> {
        let size = self.obj.space()?.size();
        let mut vec = Vec::with_capacity(size);
        self.read_into_buf(vec.as_mut_ptr(), None, None).map(|()| {
            unsafe {
                vec.set_len(size);
            };
            vec
        })
    }

    /// Reads a dataset/attribute into an existing buffer in memory order.
    pub fn read_into_raw<T>(&self, buff: &mut [T]) -> Result<usize>
    where
        T: H5Type + Copy,
    {
        let obj_size = self.obj.space()?.size();

        if buff.len() < obj_size {
            fail!("Buffer size does not match with dataset");
        }

        self.read_into_buf(buff.as_mut_ptr(), None, None)?;
        Ok(obj_size)
    }

    /// Reads a dataset/attribute into a 1-dimensional array.
    ///
    /// The dataset/attribute must be 1-dimensional.
    pub fn read_1d<T: H5Type>(&self) -> Result<Array1<T>> {
        self.read()
    }

    /// Reads the given `slice` of the dataset into a 1-dimensional array.
    /// The slice must yield a 1-dimensional result.
    pub fn read_slice_1d<T, S>(&self, selection: S) -> Result<Array1<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.read_slice(selection)
    }

    /// Reads a dataset/attribute into a 2-dimensional array.
    ///
    /// The dataset/attribute must be 2-dimensional.
    pub fn read_2d<T: H5Type>(&self) -> Result<Array2<T>> {
        self.read()
    }

    /// Reads the given `slice` of the dataset into a 2-dimensional array.
    /// The slice must yield a 2-dimensional result.
    pub fn read_slice_2d<T, S>(&self, selection: S) -> Result<Array2<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.read_slice(selection)
    }

    /// Reads a dataset/attribute into an array with dynamic number of dimensions.
    pub fn read_dyn<T: H5Type>(&self) -> Result<ArrayD<T>> {
        self.read()
    }

    /// Reads a scalar dataset/attribute.
    pub fn read_scalar<T: H5Type>(&self) -> Result<T> {
        let obj_ndim = self.obj.get_shape()?.ndim();
        ensure!(obj_ndim == 0, "ndim mismatch: expected scalar, got {}", obj_ndim);
        let mut val = mem::MaybeUninit::<T>::uninit();
        self.read_into_buf(val.as_mut_ptr(), None, None).map(|()| unsafe { val.assume_init() })
    }
}

/// A type for writing data into a [`Container`].
#[derive(Debug)]
pub struct Writer<'a> {
    obj: &'a Container,
    conv: Conversion,
    dxpl: Option<DatasetTransfer>,
    /// Set by [`Writer::transfer`]: pass the caller's list to `H5Dwrite` unchanged so HDF5 records
    /// how the transfer was done on it. [`Writer::dxpl`] keeps the list unmodified instead.
    xfer_direct: bool,
}

impl<'a> Writer<'a> {
    /// Creates a writer for a dataset/attribute.
    ///
    /// Any conversions (including hard/soft) are allowed by default.
    pub fn new(obj: &'a Container) -> Self {
        Self { obj, conv: Conversion::Soft, dxpl: None, xfer_direct: false }
    }

    /// Write datasets with the given transfer properties, e.g. a collective MPI-IO transfer, which
    /// parallel HDF5 requires for writing a filtered (e.g. compressed) dataset from more than one
    /// rank. Attributes are written without them, as HDF5 takes none for an attribute. HDF5
    /// records how each write was done on the given list.
    ///
    /// A write of an empty selection still calls into HDF5 (selecting nothing), whether or not a
    /// transfer list is set, since a collective transfer needs every rank to take part. Errors
    /// before that call (e.g. an invalid selection) are not shared between ranks: a rank failing
    /// there leaves the others waiting in the collective call.
    ///
    /// Unlike [`dxpl`](Self::dxpl), this passes the caller's list to `H5Dwrite` unchanged so that
    /// [`DatasetTransfer::actual_io_mode`] and [`DatasetTransfer::no_collective_cause`] report how
    /// the transfer was done (the upstream behaviour). `dxpl` copies the list instead and leaves
    /// the caller's copy untouched.
    pub fn transfer(mut self, plist: &DatasetTransfer) -> Self {
        self.dxpl = Some(plist.clone());
        self.xfer_direct = true;
        self
    }

    /// Set maximum allowed conversion level.
    pub fn conversion(mut self, conv: Conversion) -> Self {
        self.conv = conv;
        self
    }

    /// Disallow all conversions.
    pub fn no_convert(mut self) -> Self {
        self.conv = Conversion::NoOp;
        self
    }

    /// Sets the dataset transfer property list (DXPL) for dataset writes.
    ///
    /// The caller-supplied `dxpl` is **never mutated**: before each `H5Dwrite`, `hdf5-rt`
    /// deep-copies the property list via `H5Pcopy` so HDF5's internal transfer-status
    /// updates (e.g. selection-IO mode tracking in HDF5 1.14+) do not modify the caller's
    /// property list.
    pub fn dxpl(mut self, dxpl: &DatasetTransfer) -> Self {
        self.dxpl = Some(dxpl.clone());
        // clear the flag in case `transfer` was called earlier on the same writer
        self.xfer_direct = false;
        self
    }

    fn prepare_write_dxpl(&self) -> Result<Option<DatasetTransfer>> {
        match self.dxpl {
            // `transfer`: the handle is shared, so HDF5 records the transfer status on the
            // caller's list, which is what `actual_io_mode` / `no_collective_cause` read.
            Some(ref user_dxpl) if self.xfer_direct => Ok(Some(user_dxpl.clone())),
            // `dxpl`: deep-copy so HDF5's internal status updates leave the caller's list alone.
            Some(ref user_dxpl) => Ok(Some(user_dxpl.copy()?)),
            None => Ok(None),
        }
    }

    fn write_from_buf<T: H5Type>(
        &self,
        buf: *const T,
        fspace: Option<&Dataspace>,
        mspace: Option<&Dataspace>,
    ) -> Result<()> {
        let file_dtype = self.obj.dtype()?;
        let mem_dtype = Datatype::from_type::<T>()?;
        mem_dtype.ensure_convertible(&file_dtype, self.conv)?;
        let (obj_id, tp_id) = (self.obj.id(), mem_dtype.id());

        if self.obj.is_attr() {
            ensure!(
                self.dxpl.is_none(),
                "Dataset transfer property list (DXPL) cannot be used on attributes"
            );
            h5try!(H5Awrite(obj_id, tp_id, buf.cast()));
        } else {
            let fspace_id = fspace.map_or(H5S_ALL, |f| f.id());
            let mspace_id = mspace.map_or(H5S_ALL, |m| m.id());
            let xfer = self.prepare_write_dxpl()?;
            let xfer_id = xfer.as_ref().map_or(H5P_DEFAULT, |p| p.id());
            h5try!(H5Dwrite(obj_id, tp_id, mspace_id, fspace_id, xfer_id, buf.cast()));
        }
        Ok(())
    }

    /// Writes all data from the array `arr` into the given `slice` of the target dataset.
    /// The shape of `arr` must match the shape the set of elements included in the slice.
    /// If the array has a fixed number of dimensions, it must match the dimensionality of
    /// dataset. Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn write_slice<'b, A, T, S, D>(&self, arr: A, selection: S) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        ensure!(!self.obj.is_attr(), "Slicing cannot be used on attribute datasets");

        let selection = selection.try_into()?;
        let obj_space = self.obj.space()?;

        let out_shape = selection.out_shape(obj_space.shape())?;
        let out_size: Ix = out_shape.iter().product();
        let fspace = obj_space.select(selection)?;
        let fsize = fspace.selection_size()?;
        let view = arr.into();

        if let Some(ndim) = D::NDIM {
            let out_ndim = out_shape.len();
            ensure!(ndim == out_ndim, "Selection ndim ({}) != array ndim ({})", out_ndim, ndim);
        } else {
            ensure!(
                view.shape() == out_shape.as_slice(),
                "Shape mismatch: memory ({:?}) != destination ({:?})",
                view.shape(),
                out_shape
            );
        }
        ensure!(
            out_size == fsize,
            "Selected size mismatch: {} != {} (shouldn't happen)",
            out_size,
            fsize
        );

        let global_extent = obj_space.checked_extent_size()?;
        match classify_selection_transfer(global_extent, fsize, obj_space.is_scalar()) {
            SelectionTransferPlan::SkipGlobalEmpty => Ok(()),
            SelectionTransferPlan::ParticipateEmpty => {
                let fspace_none = fspace.select_none()?;
                let mspace_none = make_empty_memory_space()?;
                self.write_from_buf(view.as_ptr(), Some(&fspace_none), Some(&mspace_none))
            }
            SelectionTransferPlan::TransferScalar => self.write(view),
            SelectionTransferPlan::TransferSimple { .. } => {
                let mspace = Dataspace::try_new(view.shape())?;
                // TODO: support strided arrays (C-ordering we have to require regardless)
                ensure!(
                    view.is_standard_layout(),
                    "Input array is not in standard layout or non-contiguous"
                );

                self.write_from_buf(view.as_ptr(), Some(&fspace), Some(&mspace))
            }
        }
    }

    /// Writes `data`, in C order, to the elements selected by `selection`.
    ///
    /// `data.len()` must equal the number of selected elements (determined via checked
    /// `H5Sget_select_npoints`), otherwise an error is returned before `H5Dwrite`.
    ///
    /// # Collective MPI-I/O Empty-Selection Contract
    ///
    /// - When this rank selects `0` elements on a non-empty global dataset, `H5S_SEL_NONE`
    ///   is selected on both file and memory dataspaces and `H5Dwrite` is **still invoked**
    ///   so collective transfers do not deadlock.
    /// - When the global dataset extent is `0`, payload transfer is skipped consistently
    ///   across all ranks.
    ///
    /// Cannot be used on attributes.
    pub fn write_slice_raw<T, S>(&self, data: &[T], selection: S) -> Result<()>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        ensure!(!self.obj.is_attr(), "Slicing cannot be used on attribute datasets");

        let selection = selection.try_into()?;
        let obj_space = self.obj.space()?;
        let fspace = obj_space.select(selection)?;
        let selected = fspace.selection_size()?;
        ensure!(
            data.len() == selected,
            "Data length ({}) != selection size ({})",
            data.len(),
            selected
        );

        let global_extent = obj_space.checked_extent_size()?;
        match classify_selection_transfer(global_extent, selected, obj_space.is_scalar()) {
            SelectionTransferPlan::SkipGlobalEmpty => Ok(()),
            SelectionTransferPlan::ParticipateEmpty => {
                let fspace_none = fspace.select_none()?;
                let mspace_none = make_empty_memory_space()?;
                self.write_from_buf(data.as_ptr(), Some(&fspace_none), Some(&mspace_none))
            }
            SelectionTransferPlan::TransferScalar => self.write_from_buf(data.as_ptr(), None, None),
            SelectionTransferPlan::TransferSimple { npoints } => {
                let mspace = Dataspace::try_new([npoints])?;
                self.write_from_buf(data.as_ptr(), Some(&fspace), Some(&mspace))
            }
        }
    }

    /// Writes raw bytes to a dataset using an explicit fixed-size, pointer-free memory
    /// [`Datatype`] and explicit memory/file [`Dataspace`] selections.
    ///
    /// Enforces the same memory-datatype, checked `H5Sget_select_npoints`, dense 0-offset
    /// memory selection, byte-length bounds, and collective empty-selection contracts as
    /// [`Reader::read_bytes_into`].
    pub fn write_bytes(
        &self,
        mem_dtype: &Datatype,
        mem_space: &Dataspace,
        file_space: &Dataspace,
        buf: &[u8],
    ) -> Result<()> {
        ensure!(!self.obj.is_attr(), "Raw byte transfers cannot be used on attribute datasets");

        let dtype_size = ensure_fixed_size_pointer_free_dtype(mem_dtype)?;
        let file_npoints = file_space.selection_size()?;
        let mem_npoints = mem_space.selection_size()?;
        ensure!(
            file_npoints == mem_npoints,
            "File selection size ({}) != memory selection size ({})",
            file_npoints,
            mem_npoints
        );
        ensure_dense_zero_offset_memory_space(mem_space, mem_npoints)?;
        let _ = check_byte_buffer_len(mem_npoints, dtype_size, buf.len())?;

        let file_dtype = self.obj.dtype()?;
        mem_dtype.ensure_convertible(&file_dtype, self.conv)?;

        let obj_space = self.obj.space()?;
        let global_extent = obj_space.checked_extent_size()?;
        match classify_selection_transfer(global_extent, file_npoints, obj_space.is_scalar()) {
            SelectionTransferPlan::SkipGlobalEmpty => Ok(()),
            SelectionTransferPlan::ParticipateEmpty => {
                let fspace_none = file_space.select_none()?;
                let mspace_none = mem_space.select_none()?;
                let xfer = self.prepare_write_dxpl()?;
                let xfer_id = xfer.as_ref().map_or(H5P_DEFAULT, |p| p.id());
                h5try!(H5Dwrite(
                    self.obj.id(),
                    mem_dtype.id(),
                    mspace_none.id(),
                    fspace_none.id(),
                    xfer_id,
                    buf.as_ptr().cast()
                ));
                Ok(())
            }
            SelectionTransferPlan::TransferScalar
            | SelectionTransferPlan::TransferSimple { .. } => {
                let xfer = self.prepare_write_dxpl()?;
                let xfer_id = xfer.as_ref().map_or(H5P_DEFAULT, |p| p.id());
                h5try!(H5Dwrite(
                    self.obj.id(),
                    mem_dtype.id(),
                    mem_space.id(),
                    file_space.id(),
                    xfer_id,
                    buf.as_ptr().cast()
                ));
                Ok(())
            }
        }
    }

    /// Writes an n-dimensional array view into a dataset/attribute.
    ///
    /// The shape of the view must match the shape of the dataset/attribute exactly.
    /// The input argument must be convertible to an array view (this includes slices).
    pub fn write<'b, A, T, D>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        D: ndarray::Dimension,
    {
        let view = arr.into();
        ensure!(
            view.is_standard_layout(),
            "input array is not in standard layout or is not contiguous"
        );

        let src = view.shape();
        let dst = &*self.obj.get_shape()?;
        if src != dst {
            fail!("shape mismatch when writing: memory = {:?}, destination = {:?}", src, dst);
        }

        self.write_from_buf(view.as_ptr(), None, None)
    }

    /// Writes a 1-dimensional array view into a dataset/attribute in memory order.
    ///
    /// The number of elements in the view must match the number of elements in the
    /// destination dataset/attribute. The input argument must be convertible to a
    /// 1-dimensional array view (this includes slices).
    pub fn write_raw<'b, A, T>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView1<'b, T>>,
        T: H5Type,
    {
        let view = arr.into();
        ensure!(
            view.is_standard_layout(),
            "input array is not in standard layout or is not contiguous"
        );

        let src = view.len();
        let dst = self.obj.get_shape()?.size();
        if src != dst {
            fail!("length mismatch when writing: memory = {:?}, destination = {:?}", src, dst);
        }
        self.write_from_buf(view.as_ptr(), None, None)
    }

    /// Writes a scalar dataset/attribute.
    pub fn write_scalar<T: H5Type>(&self, val: &T) -> Result<()> {
        let ndim = self.obj.get_shape()?.ndim();
        ensure!(ndim == 0, "ndim mismatch: expected scalar, got {}", ndim);
        self.write_from_buf(val as *const _, None, None)
    }
}

/// A reader for a 1-dimensional dataset of bytes.
#[derive(Debug, Clone)]
pub struct ByteReader {
    obj: Container,
    pos: u64,
    dt: Datatype,
    obj_space: Dataspace,
    xfer: PropertyList,
}

impl ByteReader {
    /// Creates a new `ByteReader` for the given [`Container`].
    ///
    /// # Panics
    /// Panics if `obj` is not 1-dimensional.
    ///
    /// # Errors
    ///
    /// Returns an error if `obj` does not contain bytes or if the underlying library calls fail.
    pub fn new(obj: &Container) -> Result<Self> {
        ensure!(!obj.is_attr(), "ByteReader cannot be used on attribute datasets");

        let obj = obj.clone();
        let file_dtype = obj.dtype()?;
        let mem_dtype = Datatype::from_type::<u8>()?;
        file_dtype.ensure_convertible(&mem_dtype, Conversion::NoOp)?;

        let obj_space = obj.space()?;
        ensure!(obj_space.shape().len() == 1, "Only rank 1 datasets can be read via ByteReader");
        let xfer = PropertyList::from_id(h5call!(H5Pcreate(*crate::globals::H5P_DATASET_XFER))?)?;
        // Always use libc allocator for vlen data (HDF5 allocator not available in runtime-loading mode)
        crate::hl::plist::set_vlen_manager_libc(xfer.id())?;
        Ok(Self { obj, pos: 0, obj_space, dt: mem_dtype, xfer })
    }

    fn dataset_len(&self) -> usize {
        self.obj_space.shape()[0]
    }

    fn remaining_len(&self) -> usize {
        self.dataset_len().saturating_sub(self.pos as usize)
    }

    /// Returns `true` if the reader has no more bytes to read.
    pub fn is_empty(&self) -> bool {
        self.pos >= self.dataset_len() as u64
    }
}

impl io::Read for ByteReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let pos = self.pos as usize;
        let amt = std::cmp::min(buf.len(), self.remaining_len());
        let selection = Selection::new(pos..pos + amt);
        let out_shape = selection.out_shape(self.obj_space.shape())?;
        let fspace = self.obj_space.select(selection)?;
        let mspace = Dataspace::try_new(&out_shape)?;
        h5call!(H5Dread(
            self.obj.id(),
            self.dt.id(),
            mspace.id(),
            fspace.id(),
            self.xfer.id(),
            buf.as_mut_ptr().cast()
        ))?;
        self.pos += amt as u64;
        Ok(out_shape[0])
    }
}

impl io::Seek for ByteReader {
    fn seek(&mut self, style: io::SeekFrom) -> io::Result<u64> {
        let (base_pos, offset) = match style {
            io::SeekFrom::Start(n) => {
                self.pos = n;
                return Ok(n);
            }
            io::SeekFrom::End(n) => (self.dataset_len() as u64, n),
            io::SeekFrom::Current(n) => (self.pos, n),
        };
        let new_pos = if offset.is_negative() {
            base_pos.checked_sub(offset.wrapping_abs() as u64)
        } else {
            base_pos.checked_add(offset as u64)
        };
        match new_pos {
            Some(n) => {
                self.pos = n;
                Ok(self.pos)
            }
            None => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek to a negative or overflowing position",
            )),
        }
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        Ok(self.pos)
    }
}

#[repr(transparent)]
#[derive(Clone)]
/// An object which can be read or written to.
pub struct Container(Handle);

impl ObjectClass for Container {
    const NAME: &'static str = "container";
    const VALID_TYPES: &'static [H5I_type_t] = &[H5I_DATASET, H5I_ATTR];

    fn from_handle(handle: Handle) -> Self {
        Self(handle)
    }

    fn handle(&self) -> &Handle {
        &self.0
    }
}

impl Debug for Container {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.debug_fmt(f)
    }
}

impl Deref for Container {
    type Target = Location;

    fn deref(&self) -> &Location {
        unsafe { self.transmute() }
    }
}

impl Container {
    pub(crate) fn is_attr(&self) -> bool {
        self.handle().id_type() == H5I_ATTR
    }

    /// Creates a reader wrapper for this dataset/attribute, allowing to
    /// set custom type conversion options when reading.
    pub fn as_reader(&self) -> Reader<'_> {
        Reader::new(self)
    }

    /// Creates a writer wrapper for this dataset/attribute, allowing to
    /// set custom type conversion options when writing.
    pub fn as_writer(&self) -> Writer<'_> {
        Writer::new(self)
    }

    /// Creates `ByteReader` which implements [`Read`](std::io::Read)
    /// and [`Seek`](std::io::Seek).
    ///
    /// ``ByteReader`` only supports 1-D `u8` datasets.
    pub fn as_byte_reader(&self) -> Result<ByteReader> {
        ByteReader::new(self)
    }

    /// Returns the datatype of the dataset/attribute.
    pub fn dtype(&self) -> Result<Datatype> {
        if self.is_attr() {
            Datatype::from_id(h5try!(H5Aget_type(self.id())))
        } else {
            Datatype::from_id(h5try!(H5Dget_type(self.id())))
        }
    }

    /// Returns the dataspace of the dataset/attribute.
    pub fn space(&self) -> Result<Dataspace> {
        if self.is_attr() {
            Dataspace::from_id(h5try!(H5Aget_space(self.id())))
        } else {
            Dataspace::from_id(h5try!(H5Dget_space(self.id())))
        }
    }

    #[doc(hidden)]
    pub fn get_shape(&self) -> Result<Vec<Ix>> {
        self.space().map(|s| s.shape())
    }

    /// Returns the shape of the dataset/attribute.
    pub fn shape(&self) -> Vec<Ix> {
        self.space().ok().map_or_else(Vec::new, |s| s.shape())
    }

    /// Returns the number of dimensions in the dataset/attribute.
    pub fn ndim(&self) -> usize {
        self.space().ok().map_or(0, |s| s.ndim())
    }

    /// Returns the total number of elements in the dataset/attribute.
    pub fn size(&self) -> usize {
        self.shape().iter().product()
    }

    /// Returns whether this dataset/attribute is a scalar.
    pub fn is_scalar(&self) -> bool {
        self.space().ok().map_or(false, |s| s.is_scalar())
    }

    /// Returns the amount of file space required for the dataset/attribute. Note that this
    /// only accounts for the space which has actually been allocated (it can be equal to zero).
    pub fn storage_size(&self) -> u64 {
        if self.is_attr() {
            h5lock!(H5Aget_storage_size(self.id())) as _
        } else {
            h5lock!(H5Dget_storage_size(self.id())) as _
        }
    }

    /// Reads a dataset/attribute into an n-dimensional array.
    ///
    /// If the array has a fixed number of dimensions, it must match the dimensionality
    /// of the dataset/attribute.
    pub fn read<T: H5Type, D: ndarray::Dimension>(&self) -> Result<Array<T, D>> {
        self.as_reader().read()
    }

    /// Reads a dataset/attribute into a vector in memory order.
    pub fn read_raw<T: H5Type>(&self) -> Result<Vec<T>> {
        self.as_reader().read_raw()
    }

    /// Reads a dataset/attribute into a vector in memory order.
    pub fn read_into_raw<T: H5Type + Copy>(&self, buffer: &mut [T]) -> Result<usize> {
        self.as_reader().read_into_raw(buffer)
    }

    /// Reads a dataset/attribute into a 1-dimensional array.
    ///
    /// The dataset/attribute must be 1-dimensional.
    pub fn read_1d<T: H5Type>(&self) -> Result<Array1<T>> {
        self.as_reader().read_1d()
    }

    /// Reads the given `slice` of the dataset into a 1-dimensional array.
    /// The slice must yield a 1-dimensional result.
    pub fn read_slice_1d<T, S>(&self, selection: S) -> Result<Array1<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.as_reader().read_slice_1d(selection)
    }

    /// Reads a dataset/attribute into a 2-dimensional array.
    ///
    /// The dataset/attribute must be 2-dimensional.
    pub fn read_2d<T: H5Type>(&self) -> Result<Array2<T>> {
        self.as_reader().read_2d()
    }

    /// Reads the given `slice` of the dataset into a 2-dimensional array.
    /// The slice must yield a 2-dimensional result.
    pub fn read_slice_2d<T, S>(&self, selection: S) -> Result<Array2<T>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.as_reader().read_slice_2d(selection)
    }

    /// Reads a dataset/attribute into an array with dynamic number of dimensions.
    pub fn read_dyn<T: H5Type>(&self) -> Result<ArrayD<T>> {
        self.as_reader().read_dyn()
    }

    /// Reads a slice of an n-dimensional array.
    /// If the dimensionality `D` has a fixed number of dimensions, it must match the dimensionality of
    /// the slice, after singleton dimensions are dropped.
    /// Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn read_slice<T, S, D>(&self, selection: S) -> Result<Array<T, D>>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        self.as_reader().read_slice(selection)
    }

    /// Reads the elements selected by `selection`, in C order, into `buf`.
    ///
    /// See [`Reader::read_slice_into_raw`].
    pub fn read_slice_into_raw<T, S>(&self, selection: S, buf: &mut [T]) -> Result<usize>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.as_reader().read_slice_into_raw(selection, buf)
    }

    /// Writes `data`, in C order, to the elements selected by `selection`.
    ///
    /// See [`Writer::write_slice_raw`].
    pub fn write_slice_raw<T, S>(&self, data: &[T], selection: S) -> Result<()>
    where
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
    {
        self.as_writer().write_slice_raw(data, selection)
    }

    /// Reads a scalar dataset/attribute.
    pub fn read_scalar<T: H5Type>(&self) -> Result<T> {
        self.as_reader().read_scalar()
    }

    /// Writes an n-dimensional array view into a dataset/attribute.
    ///
    /// The shape of the view must match the shape of the dataset/attribute exactly.
    /// The input argument must be convertible to an array view (this includes slices).
    pub fn write<'b, A, T, D>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        D: ndarray::Dimension,
    {
        self.as_writer().write(arr)
    }

    /// Writes a 1-dimensional array view into a dataset/attribute in memory order.
    ///
    /// The number of elements in the view must match the number of elements in the
    /// destination dataset/attribute. The input argument must be convertible to a
    /// 1-dimensional array view (this includes slices).
    pub fn write_raw<'b, A, T>(&self, arr: A) -> Result<()>
    where
        A: Into<ArrayView1<'b, T>>,
        T: H5Type,
    {
        self.as_writer().write_raw(arr)
    }

    /// Writes all data from the array `arr` into the given `slice` of the target dataset.
    /// The shape of `arr` must match the shape the set of elements included in the slice.
    /// If the array has a fixed number of dimensions, it must match the dimensionality of
    /// dataset. Use the multi-dimensional slice macro `s![]` from `ndarray` to conveniently create
    /// a multidimensional slice.
    pub fn write_slice<'b, A, T, S, D>(&self, arr: A, selection: S) -> Result<()>
    where
        A: Into<ArrayView<'b, T, D>>,
        T: H5Type,
        S: TryInto<Selection>,
        Error: From<S::Error>,
        D: ndarray::Dimension,
    {
        self.as_writer().write_slice(arr, selection)
    }

    /// Writes a scalar dataset/attribute.
    pub fn write_scalar<T: H5Type>(&self, val: &T) -> Result<()> {
        self.as_writer().write_scalar(val)
    }
}

#[cfg(test)]
pub mod tests;
