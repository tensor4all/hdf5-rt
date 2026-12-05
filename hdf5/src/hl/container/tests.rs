use ndarray::{arr1, arr2, s};

use crate::internal_prelude::*;

/// Every failure below is caught in Rust before HDF5 is called, so none of them carries an
/// HDF5 error stack. If a check is dropped, HDF5 fails later and this catches it.
#[track_caller]
fn assert_is_internal(err: &Error) {
    assert!(err.stack().is_none(), "expected a Rust-side error, got an HDF5 stack: {err:?}");
}

/// Reading with the wrong dimensionality.
#[test]
pub fn test_read_ndim_mismatch() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
        ds.write(&arr2(&[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])).unwrap();

        let err = ds.read_1d::<i32>().unwrap_err();
        assert_eq!(err.to_string(), "ndim mismatch: expected 1, got 2");
        assert_is_internal(&err);

        // the same container logic backs attributes
        let attr = ds.new_attr::<i32>().shape([2, 2]).create("a").unwrap();
        let err = attr.read_1d::<i32>().unwrap_err();
        assert_eq!(err.to_string(), "ndim mismatch: expected 1, got 2");
        assert_is_internal(&err);

        // matching read
        assert_eq!(ds.read_2d::<i32>().unwrap().dim(), (4, 3));
    })
}

/// Reading a non-scalar as a scalar, and writing a scalar to a non-scalar.
#[test]
pub fn test_scalar_ndim_mismatch() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
        let err = ds.read_scalar::<i32>().unwrap_err();
        assert_eq!(err.to_string(), "ndim mismatch: expected scalar, got 2");
        assert_is_internal(&err);

        let err = ds.write_scalar(&1i32).unwrap_err();
        assert_eq!(err.to_string(), "ndim mismatch: expected scalar, got 2");
        assert_is_internal(&err);

        let scalar = file.new_dataset::<i32>().shape(()).create("s").unwrap();
        scalar.write_scalar(&42i32).unwrap();
        assert_eq!(scalar.read_scalar::<i32>().unwrap(), 42);
    })
}

/// Writing an array whose shape does not match the destination.
#[test]
pub fn test_write_shape_mismatch() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
        let err = ds.write(&arr1(&[1i32, 2, 3])).unwrap_err();
        assert_eq!(
            err.to_string(),
            "shape mismatch when writing: memory = [3], destination = [4, 3]"
        );
        assert_is_internal(&err);

        // correctly shaped write
        ds.write(&arr2(&[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])).unwrap();
    })
}

/// Selecting outside the extents of the container.
#[test]
pub fn test_selection_out_of_bounds() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
        let err = ds.read_slice_1d::<i32, _>(s![99, ..]).unwrap_err();
        assert_eq!(err.to_string(), "Index 99 out of bounds for axis 0 with size 4");
        assert_is_internal(&err);

        let err = ds.write_slice(&arr1(&[1i32, 2, 3]), s![99, ..]).unwrap_err();
        assert_eq!(err.to_string(), "Index 99 out of bounds for axis 0 with size 4");
        assert_is_internal(&err);

        // in-bounds selection
        assert_eq!(ds.read_slice_1d::<i32, _>(s![3, ..]).unwrap().len(), 3);
    })
}

/// Reading as a type with no conversion path from the stored type.
#[test]
pub fn test_no_conversion_path() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<hdf5_types::FixedAscii<8>>().shape([2]).create("s").unwrap();
        let err = ds.read_1d::<i32>().unwrap_err();
        assert_eq!(
            err.to_string(),
            "no conversion paths found from '<HDF5 datatype: string (len 8)>' to '<HDF5 datatype: int32>'"
        );
        assert_is_internal(&err);
    })
}

/// Demanding a stricter conversion than the types allow.
#[test]
pub fn test_conversion_level_too_strict() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([2]).create("d").unwrap();
        ds.write(&arr1(&[1i32, 2])).unwrap();

        // i32 -> i64 is a hard conversion, so demanding no-op must fail
        let err = ds.as_reader().no_convert().read_1d::<i64>().unwrap_err();
        assert_eq!(
            err.to_string(),
            "Cannot convert from int32 to int64, required conversion no-op; available: hard"
        );
        assert_is_internal(&err);

        // the default (soft) allows it, and no-op is fine for the exact type
        assert_eq!(ds.read_1d::<i64>().unwrap(), arr1(&[1i64, 2]));
        assert_eq!(ds.as_reader().no_convert().read_1d::<i32>().unwrap(), arr1(&[1i32, 2]));
    })
}

/// Tiling a dataset with `write_slice_raw` and reading it back with `read_slice_into_raw`.
#[test]
pub fn test_slice_raw_roundtrip_1d_2d_3d() {
    with_tmp_file(|file| {
        // 1-D
        let ds = file.new_dataset::<i32>().shape([10]).create("d1").unwrap();
        let blocks1 = [(0usize, 4usize), (4, 10)];
        for &(a, b) in &blocks1 {
            let data: Vec<i32> = (a..b).map(|i| i as i32).collect();
            ds.write_slice_raw(&data, a..b).unwrap();
        }
        assert_eq!(ds.read_raw::<i32>().unwrap(), (0..10).collect::<Vec<i32>>());
        for &(a, b) in &blocks1 {
            let mut buf = vec![0i32; b - a];
            assert_eq!(ds.read_slice_into_raw(a..b, &mut buf).unwrap(), b - a);
            assert_eq!(buf, (a as i32..b as i32).collect::<Vec<_>>());
        }

        // 2-D (4x6), tiled in 2x3 blocks
        let ds = file.new_dataset::<i32>().shape([4, 6]).create("d2").unwrap();
        let val2 = |i: usize, j: usize| (i * 6 + j) as i32;
        for bi in 0..2 {
            for bj in 0..2 {
                let (r, c) = (bi * 2..bi * 2 + 2, bj * 3..bj * 3 + 3);
                let data: Vec<i32> =
                    r.clone().flat_map(|i| c.clone().map(move |j| val2(i, j))).collect();
                ds.write_slice_raw(&data, s![r, c]).unwrap();
            }
        }
        let all: Vec<i32> = (0..4).flat_map(|i| (0..6).map(move |j| val2(i, j))).collect();
        assert_eq!(ds.read_raw::<i32>().unwrap(), all);
        for bi in 0..2 {
            for bj in 0..2 {
                let (r, c) = (bi * 2..bi * 2 + 2, bj * 3..bj * 3 + 3);
                let want: Vec<i32> =
                    r.clone().flat_map(|i| c.clone().map(move |j| val2(i, j))).collect();
                let mut buf = vec![0i32; 6];
                ds.read_slice_into_raw(s![r, c], &mut buf).unwrap();
                assert_eq!(buf, want);
            }
        }

        // 3-D (2x4x6), tiled in 1x2x3 blocks
        let ds = file.new_dataset::<i32>().shape([2, 4, 6]).create("d3").unwrap();
        let val3 = |i: usize, j: usize, k: usize| (i * 24 + j * 6 + k) as i32;
        let blocks = || {
            (0..2).flat_map(|a| {
                (0..2)
                    .flat_map(move |b| (0..2).map(move |c| (a, b * 2..b * 2 + 2, c * 3..c * 3 + 3)))
            })
        };
        for (a, r, c) in blocks() {
            let data: Vec<i32> =
                r.clone().flat_map(|j| c.clone().map(move |k| val3(a, j, k))).collect();
            ds.write_slice_raw(&data, s![a..a + 1, r, c]).unwrap();
        }
        let all: Vec<i32> = (0..2)
            .flat_map(|i| (0..4).flat_map(move |j| (0..6).map(move |k| val3(i, j, k))))
            .collect();
        assert_eq!(ds.read_raw::<i32>().unwrap(), all);
        for (a, r, c) in blocks() {
            let want: Vec<i32> =
                r.clone().flat_map(|j| c.clone().map(move |k| val3(a, j, k))).collect();
            let mut buf = vec![0i32; 6];
            ds.read_slice_into_raw(s![a..a + 1, r, c], &mut buf).unwrap();
            assert_eq!(buf, want);
        }
    })
}

/// Length mismatch and out-of-range selections fail and leave the dataset unchanged.
#[test]
pub fn test_slice_raw_errors_leave_dataset_unchanged() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([4, 3]).create("d").unwrap();
        let init: Vec<i32> = (0..12).collect();
        ds.write_raw(&init).unwrap();

        // length mismatch (Rust-side error, before any HDF5 call)
        let err = ds.write_slice_raw(&[1i32, 2, 3], s![0..2, ..]).unwrap_err();
        assert_eq!(err.to_string(), "Data length (3) != selection size (6)");
        assert_is_internal(&err);
        let mut buf = [0i32; 5];
        let err = ds.read_slice_into_raw(s![0..2, ..], &mut buf).unwrap_err();
        assert_eq!(err.to_string(), "Buffer length (5) != selection size (6)");
        assert_is_internal(&err);
        assert_eq!(buf, [0; 5]);

        // out of range
        assert!(ds.write_slice_raw(&[9i32; 6], s![3..5, ..]).is_err());
        let mut buf = [0i32; 6];
        assert!(ds.read_slice_into_raw(s![3..5, ..], &mut buf).is_err());
        assert_eq!(buf, [0; 6]);

        assert_eq!(ds.read_raw::<i32>().unwrap(), init);

        // empty selection is a no-op
        assert_eq!(ds.read_slice_into_raw(s![1..1, ..], &mut [0i32; 0]).unwrap(), 0);
        ds.write_slice_raw::<i32, _>(&[], s![1..1, ..]).unwrap();
        assert_eq!(ds.read_raw::<i32>().unwrap(), init);
    })
}

/// Attributes are rejected, as with `read_slice`/`write_slice`. The rejection comes before the
/// length check and before the empty-selection short circuit, for any attribute dimensionality.
#[test]
pub fn test_slice_raw_rejects_attributes() {
    const MSG: &str = "Slicing cannot be used on attribute datasets";
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([2]).create("d").unwrap();
        let attr = ds.new_attr::<i32>().shape([4]).create("a").unwrap();

        // matching length
        let err = attr.write_slice_raw(&[1i32, 2], 0..2).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        assert_is_internal(&err);
        let mut buf = [0i32; 2];
        let err = attr.read_slice_into_raw(0..2, &mut buf).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        assert_is_internal(&err);

        // empty selection must still be rejected (not `Ok`)
        let err = attr.write_slice_raw::<i32, _>(&[], s![0..0]).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        let err = attr.read_slice_into_raw(s![0..0], &mut [0i32; 0]).unwrap_err();
        assert_eq!(err.to_string(), MSG);

        // length-mismatched selection reports the attribute error, not the length error
        let err = attr.write_slice_raw(&[1i32, 2, 3], 0..2).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        let mut buf = [0i32; 5];
        let err = attr.read_slice_into_raw(0..2, &mut buf).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        assert_eq!(buf, [0; 5]);

        // multi-dimensional attribute
        let attr2 = ds.new_attr::<i32>().shape([2, 3]).create("a2").unwrap();
        let err = attr2.write_slice_raw(&[0i32; 6], s![.., ..]).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        let mut buf = [0i32; 6];
        let err = attr2.read_slice_into_raw(s![.., ..], &mut buf).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        let err = attr2.write_slice_raw(&[0i32; 5], s![.., ..]).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        let err = attr2.write_slice_raw::<i32, _>(&[], s![0..0, ..]).unwrap_err();
        assert_eq!(err.to_string(), MSG);

        // scalar attribute
        let attr0 = ds.new_attr::<i32>().shape(()).create("a0").unwrap();
        let err = attr0.write_slice_raw(&[1i32], ()).unwrap_err();
        assert_eq!(err.to_string(), MSG);
        let mut buf = [0i32; 1];
        let err = attr0.read_slice_into_raw((), &mut buf).unwrap_err();
        assert_eq!(err.to_string(), MSG);
    })
}

/// A scalar (0-d) dataset goes through the `None`/`None` dataspace branch.
#[test]
pub fn test_slice_raw_scalar_dataset() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape(()).create("d").unwrap();
        ds.write_slice_raw(&[42i32], ()).unwrap();
        assert_eq!(ds.read_scalar::<i32>().unwrap(), 42);
        let mut buf = [0i32; 1];
        assert_eq!(ds.read_slice_into_raw((), &mut buf).unwrap(), 1);
        assert_eq!(buf, [42]);
    })
}

/// The raw slice methods honour the reader's conversion level.
#[test]
pub fn test_slice_raw_honours_conversion() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([4]).create("d").unwrap();
        ds.write_raw(&[1i32, 2, 3, 4]).unwrap();

        let mut buf = [0i64; 2];
        let err = ds.as_reader().no_convert().read_slice_into_raw(1..3, &mut buf).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Cannot convert from int32 to int64, required conversion no-op; available: hard"
        );
        assert_eq!(buf, [0; 2]);

        // default (soft) conversion allows it; exact type works with no-op
        assert_eq!(ds.read_slice_into_raw(1..3, &mut buf).unwrap(), 2);
        assert_eq!(buf, [2, 3]);
        let mut buf = [0i32; 2];
        ds.as_reader().no_convert().read_slice_into_raw(1..3, &mut buf).unwrap();
        assert_eq!(buf, [2, 3]);
    })
}
