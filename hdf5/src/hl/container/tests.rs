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

/// Pure unit tests for the collective empty-selection classification and byte-buffer helpers.
#[test]
pub fn test_classify_selection_transfer_and_byte_helpers() {
    use super::{
        check_byte_buffer_len, classify_selection_transfer, is_dense_zero_offset_hyperslab,
        SelectionTransferPlan,
    };

    // Global extent 0 => skip payload consistently across all ranks.
    assert_eq!(classify_selection_transfer(0, 0, false), SelectionTransferPlan::SkipGlobalEmpty);
    assert_eq!(classify_selection_transfer(0, 0, true), SelectionTransferPlan::SkipGlobalEmpty);

    // Non-empty global extent, local selection 0 => must participate with H5S_SEL_NONE.
    assert_eq!(classify_selection_transfer(24, 0, false), SelectionTransferPlan::ParticipateEmpty);
    assert_eq!(classify_selection_transfer(1, 0, true), SelectionTransferPlan::ParticipateEmpty);

    // Non-empty selections.
    assert_eq!(classify_selection_transfer(1, 1, true), SelectionTransferPlan::TransferScalar);
    assert_eq!(
        classify_selection_transfer(24, 6, false),
        SelectionTransferPlan::TransferSimple { npoints: 6 }
    );

    // Dense 0-offset regular hyperslab checks.
    assert!(is_dense_zero_offset_hyperslab(&[4, 6], &[0, 0], &[1, 6], &[2, 1], &[1, 6]));
    assert!(is_dense_zero_offset_hyperslab(&[4, 6], &[0, 0], &[1, 1], &[2, 6], &[1, 1]));
    // Non-zero start offset -> rejected.
    assert!(!is_dense_zero_offset_hyperslab(&[4, 6], &[1, 0], &[1, 1], &[2, 6], &[1, 1]));
    // Strided gap -> rejected.
    assert!(!is_dense_zero_offset_hyperslab(&[4, 6], &[0, 0], &[2, 1], &[2, 6], &[1, 1]));
    // Partial inner axis -> non-contiguous in memory -> rejected.
    assert!(!is_dense_zero_offset_hyperslab(&[4, 6], &[0, 0], &[1, 1], &[2, 3], &[1, 1]));

    // Checked byte buffer bounds (including overflow).
    assert_eq!(check_byte_buffer_len(0, 16, 0).unwrap(), 0);
    assert_eq!(check_byte_buffer_len(4, 8, 32).unwrap(), 32);
    assert_eq!(check_byte_buffer_len(4, 8, 64).unwrap(), 32);
    assert!(check_byte_buffer_len(4, 8, 31).is_err());
    assert!(check_byte_buffer_len(usize::MAX, 2, usize::MAX).is_err());
}

/// Empty point selections, empty hyperslabs on non-empty datasets (must still enter HDF5),
/// scalar empty point selections, and zero-extent datasets.
#[test]
pub fn test_slice_raw_collective_empty_selection_contract() {
    with_tmp_path(|path| {
        {
            let file = File::create(&path).unwrap();
            let ds = file.new_dataset::<i32>().shape([4, 3]).create("d2").unwrap();
            let init: Vec<i32> = (0..12).collect();
            ds.write_raw(&init).unwrap();

            // Empty point list on non-empty 2-D dataset: previously out_shape=[] (product 1)
            // broke this! Checked H5Sget_select_npoints sees 0 and participates via H5S_SEL_NONE.
            let empty_pts = Selection::from(Vec::<usize>::new());
            assert_eq!(ds.read_slice_into_raw(empty_pts.clone(), &mut [0i32; 0]).unwrap(), 0);
            ds.write_slice_raw::<i32, _>(&[], empty_pts.clone()).unwrap();
            // Reject non-empty buffer when selection is 0 elements.
            let err = ds.read_slice_into_raw(empty_pts.clone(), &mut [0i32; 1]).unwrap_err();
            assert_eq!(err.to_string(), "Buffer length (1) != selection size (0)");
            let err = ds.write_slice_raw(&[1i32], empty_pts).unwrap_err();
            assert_eq!(err.to_string(), "Data length (1) != selection size (0)");
            assert_eq!(ds.read_raw::<i32>().unwrap(), init);

            // Empty point list on a scalar dataset: must NOT fall into H5S_ALL!
            let scalar = file.new_dataset::<i32>().shape(()).create("s").unwrap();
            scalar.write_scalar(&77i32).unwrap();
            let empty_pts = Selection::from(Vec::<usize>::new());
            assert_eq!(scalar.read_slice_into_raw(empty_pts.clone(), &mut [0i32; 0]).unwrap(), 0);
            scalar.write_slice_raw::<i32, _>(&[], empty_pts).unwrap();
            assert_eq!(scalar.read_scalar::<i32>().unwrap(), 77);

            // Zero-extent dataset: skips payload consistently across all ranks.
            let zero_ds = file.new_dataset::<i32>().shape([0, 3]).create("z").unwrap();
            assert_eq!(zero_ds.read_slice_into_raw(.., &mut [0i32; 0]).unwrap(), 0);
            zero_ds.write_slice_raw::<i32, _>(&[], ..).unwrap();
        }

        // Reopen read-only to prove the behavioral distinction between:
        // (a) ParticipateEmpty (non-empty global extent, 0 selected) -> STILL calls H5Dwrite
        //     (which HDF5 rejects on a read-only file!), vs
        // (b) SkipGlobalEmpty (global extent 0) -> skips payload transfer consistently.
        let ro = File::open(&path).unwrap();
        let ds = ro.dataset("d2").unwrap();
        let err = ds.write_slice_raw::<i32, _>(&[], s![1..1, ..]).unwrap_err();
        assert!(
            err.stack().is_some(),
            "ParticipateEmpty must still invoke H5Dwrite and surface HDF5 read-only error, got: {err:?}"
        );
        let err_pts =
            ds.write_slice_raw::<i32, _>(&[], Selection::from(Vec::<usize>::new())).unwrap_err();
        assert!(
            err_pts.stack().is_some(),
            "ParticipateEmpty with empty points must still invoke H5Dwrite, got: {err_pts:?}"
        );

        let zero_ds = ro.dataset("z").unwrap();
        zero_ds.write_slice_raw::<i32, _>(&[], ..).unwrap();
    });
}

/// Safe explicit-memory-type byte transfers: fixed-size packed compounds, H5S_SEL_NONE,
/// pointer-bearing type rejection, bounds checks, and dense memory-space checks.
#[test]
pub fn test_raw_bytes_transfer_safety_and_compounds() {
    use crate::hl::datatype::CompoundMember;
    use crate::hl::plist::dataset_transfer::DatasetTransfer;
    use hdf5_types::{VarLenArray, VarLenUnicode};

    with_tmp_file(|file| {
        // Packed {r: f64, i: f64} complex compound (16 bytes).
        let f64_le = Datatype::from_type::<f64>().unwrap();
        let c128 = Datatype::compound_with_size(
            16,
            &[
                CompoundMember { name: "r".into(), offset: 0, datatype: f64_le.clone() },
                CompoundMember { name: "i".into(), offset: 8, datatype: f64_le },
            ],
        )
        .unwrap();

        let ds = file.new_dataset_builder().empty_as(&c128).shape([4]).create("z").unwrap();
        let fspace = ds.space().unwrap().select(1..3).unwrap();
        let mspace = Dataspace::try_new([2]).unwrap();

        let mut payload = Vec::with_capacity(32);
        for v in [1.5_f64, -2.5_f64, 3.0_f64, 4.25_f64] {
            payload.extend_from_slice(&v.to_ne_bytes());
        }
        let dxpl = DatasetTransfer::try_new().unwrap();
        ds.as_writer().dxpl(&dxpl).write_bytes(&c128, &mspace, &fspace, &payload).unwrap();

        let mut out = vec![0u8; 32];
        let nbytes =
            ds.as_reader().dxpl(&dxpl).read_bytes_into(&c128, &mspace, &fspace, &mut out).unwrap();
        assert_eq!(nbytes, 32);
        assert_eq!(out, payload);

        // H5S_SEL_NONE with empty byte buffer is allowed and participates in H5Dread/H5Dwrite.
        let fnone = ds.space().unwrap().select_none().unwrap();
        let mnone = mspace.select_none().unwrap();
        assert_eq!(ds.as_reader().read_bytes_into(&c128, &mnone, &fnone, &mut []).unwrap(), 0);
        ds.as_writer().write_bytes(&c128, &mnone, &fnone, &[]).unwrap();

        // Buffer too short -> error before HDF5.
        let mut short = vec![0u8; 31];
        assert!(ds.as_reader().read_bytes_into(&c128, &mspace, &fspace, &mut short).is_err());

        // Mismatched file_space vs mem_space selection size -> error.
        let mspace3 = Dataspace::try_new([3]).unwrap();
        assert!(ds.as_reader().read_bytes_into(&c128, &mspace3, &fspace, &mut [0u8; 48]).is_err());

        // Non-zero-offset memory selection -> rejected in safe API.
        let mspace_offset = Dataspace::try_new([4]).unwrap().select(1..3).unwrap();
        assert!(ds.as_reader().read_bytes_into(&c128, &mspace_offset, &fspace, &mut out).is_err());

        // Dense 0-offset regular hyperslab memory selection -> accepted.
        let mspace_prefix = Dataspace::try_new([4]).unwrap().select(0..2).unwrap();
        let mut out2 = vec![0u8; 32];
        assert_eq!(
            ds.as_reader().read_bytes_into(&c128, &mspace_prefix, &fspace, &mut out2).unwrap(),
            32
        );
        assert_eq!(out2, payload);

        // Pointer-bearing datatypes (vlen string, vlen array, reference) must be rejected.
        let vlen_str_dt = Datatype::from_type::<VarLenUnicode>().unwrap();
        let vlen_arr_dt = Datatype::from_type::<VarLenArray<i32>>().unwrap();
        let ref_dt = Datatype::from_type::<ObjectReference1>().unwrap();
        for bad_dt in [vlen_str_dt, vlen_arr_dt, ref_dt] {
            assert!(ds.as_reader().read_bytes_into(&bad_dt, &mnone, &fnone, &mut []).is_err());
            assert!(ds.as_writer().write_bytes(&bad_dt, &mnone, &fnone, &[]).is_err());
        }

        // Attributes with DXPL must error.
        let attr = ds.new_attr::<i32>().shape([1]).create("a").unwrap();
        assert!(attr.as_writer().dxpl(&dxpl).write_raw(&[1i32]).is_err());
        assert!(attr.as_reader().dxpl(&dxpl).read_raw::<i32>().is_err());
    });
}

/// 0-D (`Ix0`) array reads/writes with empty selections (`Selection::from(Vec::new())` or
/// `Extents::Null`) must return `Err` rather than constructing a dangling 0-D array.
#[test]
pub fn test_read_write_slice_rejects_0d_empty_selections() {
    with_tmp_file(|file| {
        let ds = file.new_dataset::<i32>().shape([4, 3]).create("d2").unwrap();
        let empty_pts = Selection::from(Vec::<usize>::new());
        assert!(ds.read_slice::<i32, _, ndarray::Ix0>(empty_pts.clone()).is_err());
        assert!(ds.write_slice(ndarray::arr0(42i32).view(), empty_pts).is_err());

        let null_ds = file.new_dataset::<i32>().shape(Extents::Null).create("null_ds").unwrap();
        assert!(null_ds.read_slice::<i32, _, ndarray::Ix0>(..).is_err());
        assert!(null_ds.write_slice(ndarray::arr0(42i32).view(), ..).is_err());
    });
}
