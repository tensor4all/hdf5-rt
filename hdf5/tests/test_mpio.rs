//! Pre-latch capability subprocess tests and gated parallel-HDF5 (MPIO) integration tests.
//!
//! Subprocess tests run without any MPI library installed and verify:
//! - `require_mpio` rejects serial `libhdf5` without latching it (no silent serial fallback).
//! - `require_mpio` after serial latch returns `LibraryInitError::AlreadyLatchedWithoutMpio`.
//! - Concurrent first initialization publishes `LibraryInfo` atomically across threads.
//!
//! Parallel MPIO end-to-end tests are gated behind `#[cfg(feature = "mpio")]` and runtime
//! detection of a parallel `libhdf5` + in-process `libmpi`; when absent, they skip loudly
//! with a printed reason rather than faking a pass.

use std::env;
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;

use hdf5_rt as hdf5;

const SUBPROCESS_ENV: &str = "HDF5_RT_MPIO_SUBPROCESS_CASE";

fn run_subprocess_case(test_fn_name: &str, case: &str) {
    let exe = env::current_exe().expect("failed to locate test binary");
    let output = Command::new(exe)
        .arg("--exact")
        .arg(test_fn_name)
        .arg("--nocapture")
        .env(SUBPROCESS_ENV, case)
        .output()
        .expect("failed to spawn subprocess test");

    if !output.status.success() {
        panic!(
            "subprocess case '{case}' failed (status: {})\n--- stdout ---\n{}\n--- stderr ---\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[test]
fn test_subprocess_require_mpio_rejects_serial_without_latching() {
    if env::var(SUBPROCESS_ENV).ok().as_deref() == Some("reject_serial") {
        // Explicit serial path on Linux (or a nonexistent path if not on Debian/Ubuntu) must
        // fail require_mpio AND leave the library unlatched.
        let serial_candidates = [
            "libhdf5_serial.so",
            "/usr/lib/x86_64-linux-gnu/hdf5/serial/libhdf5.so",
            "/usr/lib/aarch64-linux-gnu/hdf5/serial/libhdf5.so",
        ];
        for cand in serial_candidates {
            let err = hdf5::require_mpio(Some(cand)).unwrap_err();
            assert!(
                matches!(err, hdf5::LibraryInitError::NoParallelLibraryFound { .. }),
                "expected NoParallelLibraryFound for {cand}, got {err:?}"
            );
            assert!(
                !hdf5::sys::is_initialized(),
                "failed require_mpio({cand}) must NOT latch a serial library"
            );
        }

        // Also test default discovery when no parallel libhdf5 is present:
        match hdf5::require_mpio(None) {
            Ok(info) => {
                // Host has a parallel libhdf5: verify MPIO is genuinely available.
                assert!(info.mpio.is_available());
                assert!(hdf5::has_mpio());
            }
            Err(err) => {
                assert!(
                    matches!(err, hdf5::LibraryInitError::NoParallelLibraryFound { .. }),
                    "expected NoParallelLibraryFound, got {err:?}"
                );
                assert!(
                    !hdf5::sys::is_initialized(),
                    "failed require_mpio(None) must leave LIBRARY unlatched"
                );
            }
        }
        return;
    }

    run_subprocess_case(
        "test_subprocess_require_mpio_rejects_serial_without_latching",
        "reject_serial",
    );
}

#[test]
fn test_subprocess_require_mpio_after_serial_latch_fails() {
    if env::var(SUBPROCESS_ENV).ok().as_deref() == Some("after_serial_latch") {
        let info = hdf5::init_library(&hdf5::LibraryInitOptions::new())
            .expect("baseline init_library should load system HDF5");
        assert!(hdf5::sys::is_initialized());

        if !info.mpio.is_available() {
            let err = hdf5::require_mpio(None).unwrap_err();
            assert!(
                matches!(err, hdf5::LibraryInitError::AlreadyLatchedWithoutMpio { .. }),
                "expected AlreadyLatchedWithoutMpio after latching serial libhdf5, got {err:?}"
            );
            // Calling through a serial-only FileAccess::verify_mpio_driver must also fail cleanly.
            let fapl = hdf5::file::FileAccess::try_new().unwrap();
            assert!(!fapl.is_mpio_driver().unwrap());
            assert!(fapl.verify_mpio_driver().is_err());
        } else {
            // If the default system library happens to be parallel, require_mpio succeeds.
            let info2 =
                hdf5::require_mpio(None).expect("parallel library should satisfy require_mpio");
            assert_eq!(info2, info);
        }
        return;
    }

    run_subprocess_case(
        "test_subprocess_require_mpio_after_serial_latch_fails",
        "after_serial_latch",
    );
}

#[test]
fn test_subprocess_concurrent_first_init_atomic() {
    if env::var(SUBPROCESS_ENV).ok().as_deref() == Some("concurrent_init") {
        const NTHREADS: usize = 8;
        let barrier = Arc::new(Barrier::new(NTHREADS));
        let mut handles = Vec::with_capacity(NTHREADS);

        for _ in 0..NTHREADS {
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                let info = hdf5::init_library(&hdf5::LibraryInitOptions::new())
                    .expect("concurrent init_library should succeed");
                let observed =
                    hdf5::library_info().expect("library_info must be immediately visible");
                assert_eq!(info, observed);
                info
            }));
        }

        let results: Vec<hdf5::LibraryInfo> =
            handles.into_iter().map(|h| h.join().expect("worker thread panicked")).collect();
        for info in &results[1..] {
            assert_eq!(
                info, &results[0],
                "all concurrent callers must observe identical LibraryInfo"
            );
        }
        return;
    }

    run_subprocess_case("test_subprocess_concurrent_first_init_atomic", "concurrent_init");
}

#[test]
fn test_subprocess_init_disables_hdf5_atexit() {
    if env::var(SUBPROCESS_ENV).ok().as_deref() == Some("dont_atexit") {
        hdf5::init_library(&hdf5::LibraryInitOptions::new())
            .expect("init_library should load system HDF5");
        // Intentionally leak a live HDF5 property list handle across process exit:
        // H5dont_atexit must have run BEFORE H5open inside init_library so exit()
        // never triggers HDF5's H5_term_library infinite loop or H5FL crash.
        let fapl = hdf5::file::FileAccess::try_new().unwrap();
        std::mem::forget(fapl);
        return;
    }

    let exe = env::current_exe().expect("failed to locate test binary");
    let output = Command::new(exe)
        .arg("--exact")
        .arg("test_subprocess_init_disables_hdf5_atexit")
        .arg("--nocapture")
        .env(SUBPROCESS_ENV, "dont_atexit")
        .output()
        .expect("failed to spawn subprocess test");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "subprocess exited unsuccessfully ({})\n--- stderr ---\n{stderr}",
        output.status
    );
    assert!(
        !stderr.contains("infinite loop closing library"),
        "HDF5 atexit handler ran despite H5dont_atexit:\n{stderr}"
    );
}

#[cfg(feature = "mpio")]
mod parallel_mpio {
    use super::*;
    use hdf5::dataset::{DatasetTransfer, MpioActualTransferMode, MpioTransferMode};
    use hdf5::file::{FileAccess, FileDriver};
    use hdf5::{File, MpiFamily, OpenMode, RawMpiComm, RawMpiInfo, Selection};
    use libloading::Library;
    use ndarray::s;
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::ptr;

    /// Minimal dynamically-loaded `libmpi` wrapper used only by tests so `hdf5-rt` stays
    /// free of compile-time MPI C-header dependencies.
    struct DynMpi {
        _lib: Library,
        abi: hdf5::MpiHandleAbi,
        comm_world: RawMpiComm,
        info_null: RawMpiInfo,
        comm_rank_ptr: unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int,
        comm_size_ptr: unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int,
        comm_dup_ptr: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
        comm_free_ptr: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
        barrier_ptr: unsafe extern "C" fn(*mut c_void) -> c_int,
        info_create_ptr: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
        info_set_ptr: unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> c_int,
        info_free_ptr: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
        comm_rank_int: unsafe extern "C" fn(c_int, *mut c_int) -> c_int,
        comm_size_int: unsafe extern "C" fn(c_int, *mut c_int) -> c_int,
        comm_dup_int: unsafe extern "C" fn(c_int, *mut c_int) -> c_int,
        comm_free_int: unsafe extern "C" fn(*mut c_int) -> c_int,
        barrier_int: unsafe extern "C" fn(c_int) -> c_int,
        info_create_int: unsafe extern "C" fn(*mut c_int) -> c_int,
        info_set_int: unsafe extern "C" fn(c_int, *const c_char, *const c_char) -> c_int,
        info_free_int: unsafe extern "C" fn(*mut c_int) -> c_int,
        finalize: unsafe extern "C" fn() -> c_int,
        finalized: unsafe extern "C" fn(*mut c_int) -> c_int,
        we_initialized: bool,
    }

    impl DynMpi {
        fn load_and_init(family: Option<MpiFamily>) -> Option<Self> {
            let candidates = match family {
                Some(MpiFamily::OpenMpi) => &["libmpi.so.40", "libmpi.so", "libmpi.dylib"][..],
                Some(MpiFamily::Mpich) => {
                    &["libmpich.so", "libmpi.so.12", "libmpi.so", "libmpi.dylib"][..]
                }
                None => {
                    &["libmpi.so", "libmpi.so.40", "libmpi.so.12", "libmpich.so", "libmpi.dylib"][..]
                }
            };
            // Open libmpi with RTLD_GLOBAL on Unix so Open MPI's dynamically loaded MCA
            // plugins can resolve symbols from libmpi / libopen-pal during MPI_Init.
            let lib = candidates.iter().find_map(|c| unsafe {
                #[cfg(unix)]
                {
                    libloading::os::unix::Library::open(
                        Some(*c),
                        libc::RTLD_LAZY | libc::RTLD_GLOBAL,
                    )
                    .map(Library::from)
                    .ok()
                }
                #[cfg(not(unix))]
                {
                    Library::new(*c).ok()
                }
            })?;

            unsafe {
                let initialized_fn: unsafe extern "C" fn(*mut c_int) -> c_int = *lib
                    .get::<unsafe extern "C" fn(*mut c_int) -> c_int>(b"MPI_Initialized")
                    .ok()?;
                let init_fn: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char) -> c_int =
                    *lib.get::<unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char) -> c_int>(
                        b"MPI_Init",
                    )
                    .ok()?;
                let finalize: unsafe extern "C" fn() -> c_int =
                    *lib.get::<unsafe extern "C" fn() -> c_int>(b"MPI_Finalize").ok()?;
                let finalized: unsafe extern "C" fn(*mut c_int) -> c_int =
                    *lib.get::<unsafe extern "C" fn(*mut c_int) -> c_int>(b"MPI_Finalized").ok()?;

                let mut flag: c_int = 0;
                assert_eq!(initialized_fn(&mut flag), 0);
                let we_initialized = if flag == 0 {
                    assert_eq!(init_fn(ptr::null_mut(), ptr::null_mut()), 0);
                    true
                } else {
                    false
                };

                // Detect Open MPI vs MPICH handle ABI from exported symbols.
                let (abi, comm_world, info_null) = if let (Ok(cw), Ok(inf)) = (
                    lib.get::<*mut c_void>(b"ompi_mpi_comm_world"),
                    lib.get::<*mut c_void>(b"ompi_mpi_info_null"),
                ) {
                    // In Open MPI, ompi_mpi_comm_world and ompi_mpi_info_null are global structs;
                    // their addresses ARE the MPI_Comm / MPI_Info pointer handles.
                    (
                        hdf5::MpiHandleAbi::Pointer,
                        RawMpiComm::Pointer(*cw),
                        RawMpiInfo::Pointer(*inf),
                    )
                } else if matches!(family, Some(MpiFamily::Mpich)) {
                    // Standard MPICH constants: MPI_COMM_WORLD = 0x44000000, MPI_INFO_NULL = 0x1c000000
                    (
                        hdf5::MpiHandleAbi::Int,
                        RawMpiComm::Int(0x4400_0000_u32 as c_int),
                        RawMpiInfo::Int(0x1c00_0000_u32 as c_int),
                    )
                } else {
                    return None;
                };

                let comm_rank_ptr = *lib.get(b"MPI_Comm_rank").ok()?;
                let comm_size_ptr = *lib.get(b"MPI_Comm_size").ok()?;
                let comm_dup_ptr = *lib.get(b"MPI_Comm_dup").ok()?;
                let comm_free_ptr = *lib.get(b"MPI_Comm_free").ok()?;
                let barrier_ptr = *lib.get(b"MPI_Barrier").ok()?;
                let info_create_ptr = *lib.get(b"MPI_Info_create").ok()?;
                let info_set_ptr = *lib.get(b"MPI_Info_set").ok()?;
                let info_free_ptr = *lib.get(b"MPI_Info_free").ok()?;

                let comm_rank_int = *lib.get(b"MPI_Comm_rank").ok()?;
                let comm_size_int = *lib.get(b"MPI_Comm_size").ok()?;
                let comm_dup_int = *lib.get(b"MPI_Comm_dup").ok()?;
                let comm_free_int = *lib.get(b"MPI_Comm_free").ok()?;
                let barrier_int = *lib.get(b"MPI_Barrier").ok()?;
                let info_create_int = *lib.get(b"MPI_Info_create").ok()?;
                let info_set_int = *lib.get(b"MPI_Info_set").ok()?;
                let info_free_int = *lib.get(b"MPI_Info_free").ok()?;

                Some(Self {
                    _lib: lib,
                    abi,
                    comm_world,
                    info_null,
                    comm_rank_ptr,
                    comm_size_ptr,
                    comm_dup_ptr,
                    comm_free_ptr,
                    barrier_ptr,
                    info_create_ptr,
                    info_set_ptr,
                    info_free_ptr,
                    comm_rank_int,
                    comm_size_int,
                    comm_dup_int,
                    comm_free_int,
                    barrier_int,
                    info_create_int,
                    info_set_int,
                    info_free_int,
                    finalize,
                    finalized,
                    we_initialized,
                })
            }
        }

        fn rank(&self, comm: RawMpiComm) -> i32 {
            let mut r: c_int = -1;
            let rc = unsafe {
                match comm {
                    RawMpiComm::Pointer(c) => (self.comm_rank_ptr)(c, &mut r),
                    RawMpiComm::Int(c) => (self.comm_rank_int)(c, &mut r),
                }
            };
            assert_eq!(rc, 0, "MPI_Comm_rank failed");
            r
        }

        fn size(&self, comm: RawMpiComm) -> i32 {
            let mut s: c_int = -1;
            let rc = unsafe {
                match comm {
                    RawMpiComm::Pointer(c) => (self.comm_size_ptr)(c, &mut s),
                    RawMpiComm::Int(c) => (self.comm_size_int)(c, &mut s),
                }
            };
            assert_eq!(rc, 0, "MPI_Comm_size failed");
            s
        }

        fn comm_dup(&self, comm: RawMpiComm) -> RawMpiComm {
            unsafe {
                match comm {
                    RawMpiComm::Pointer(c) => {
                        let mut out: *mut c_void = ptr::null_mut();
                        assert_eq!((self.comm_dup_ptr)(c, &mut out), 0);
                        RawMpiComm::Pointer(out)
                    }
                    RawMpiComm::Int(c) => {
                        let mut out: c_int = 0;
                        assert_eq!((self.comm_dup_int)(c, &mut out), 0);
                        RawMpiComm::Int(out)
                    }
                }
            }
        }

        fn comm_free(&self, comm: &mut RawMpiComm) {
            unsafe {
                match comm {
                    RawMpiComm::Pointer(c) => assert_eq!((self.comm_free_ptr)(c), 0),
                    RawMpiComm::Int(c) => assert_eq!((self.comm_free_int)(c), 0),
                }
            }
        }

        fn barrier(&self, comm: RawMpiComm) {
            let rc = unsafe {
                match comm {
                    RawMpiComm::Pointer(c) => (self.barrier_ptr)(c),
                    RawMpiComm::Int(c) => (self.barrier_int)(c),
                }
            };
            assert_eq!(rc, 0, "MPI_Barrier failed");
        }

        fn info_create_with_hint(&self, key: &str, val: &str) -> RawMpiInfo {
            let k = CString::new(key).unwrap();
            let v = CString::new(val).unwrap();
            unsafe {
                match self.abi {
                    hdf5::MpiHandleAbi::Pointer => {
                        let mut info: *mut c_void = ptr::null_mut();
                        assert_eq!((self.info_create_ptr)(&mut info), 0);
                        assert_eq!((self.info_set_ptr)(info, k.as_ptr(), v.as_ptr()), 0);
                        RawMpiInfo::Pointer(info)
                    }
                    hdf5::MpiHandleAbi::Int => {
                        let mut info: c_int = 0;
                        assert_eq!((self.info_create_int)(&mut info), 0);
                        assert_eq!((self.info_set_int)(info, k.as_ptr(), v.as_ptr()), 0);
                        RawMpiInfo::Int(info)
                    }
                }
            }
        }

        fn info_free(&self, info: &mut RawMpiInfo) {
            unsafe {
                match info {
                    RawMpiInfo::Pointer(i) => assert_eq!((self.info_free_ptr)(i), 0),
                    RawMpiInfo::Int(i) => assert_eq!((self.info_free_int)(i), 0),
                }
            }
        }
    }

    impl Drop for DynMpi {
        fn drop(&mut self) {
            if self.we_initialized {
                let mut is_fin: c_int = 1;
                unsafe {
                    if (self.finalized)(&mut is_fin) == 0 && is_fin == 0 {
                        let _ = (self.finalize)();
                    }
                }
            }
        }
    }

    /// Runs the full MPIO integration scenario when a parallel `libhdf5` is available on the
    /// host; skips loudly with a printed reason when absent, except when
    /// `HDF5_RT_MPIO_TEST_DIR` is set (CI / `mpirun` mode), in which case missing parallel
    /// HDF5 or MPI fails the test loudly instead of skipping.
    #[test]
    fn test_mpio_parallel_collective_and_coexistence() {
        let shared_dir = env::var("HDF5_RT_MPIO_TEST_DIR").ok();
        let require_run = shared_dir.is_some();

        let info = match hdf5::require_mpio(None) {
            Ok(info) => info,
            Err(err) => {
                if require_run {
                    panic!(
                        "HDF5_RT_MPIO_TEST_DIR is set, refusing to skip test_mpio_parallel_collective_and_coexistence: no parallel libhdf5 available ({err})"
                    );
                }
                eprintln!(
                    "SKIPPED test_mpio_parallel_collective_and_coexistence: no parallel libhdf5 available on this host ({err})"
                );
                return;
            }
        };

        let Some(mpi) = DynMpi::load_and_init(info.mpio.mpi_family()) else {
            if require_run {
                panic!(
                    "HDF5_RT_MPIO_TEST_DIR is set, refusing to skip test_mpio_parallel_collective_and_coexistence: parallel libhdf5 loaded from '{}', but matching libmpi could not be initialized",
                    info.path
                );
            }
            eprintln!(
                "SKIPPED test_mpio_parallel_collective_and_coexistence: parallel libhdf5 loaded from '{}', but matching libmpi could not be initialized",
                info.path
            );
            return;
        };

        // Use a non-WORLD duplicated communicator and test both MPI_INFO_NULL and non-null MPI_Info.
        let mut dup_comm = mpi.comm_dup(mpi.comm_world);
        let rank = mpi.rank(dup_comm) as usize;
        let size = mpi.size(dup_comm) as usize;

        let mut custom_info = mpi.info_create_with_hint("cb_buffer_size", "1048576");

        // Shared file path across ranks (use env override under mpirun, else tempdir on rank 0 / single rank).
        let _tmp_guard =
            if shared_dir.is_none() { Some(tempfile::tempdir().unwrap()) } else { None };
        let path = match (&shared_dir, &_tmp_guard) {
            (Some(d), _) => std::path::PathBuf::from(d).join("mpio_collective.h5"),
            (None, Some(td)) => td.path().join("mpio_collective.h5"),
            _ => unreachable!(),
        };

        // Verify FAPL setup with MPI_INFO_NULL and with non-null MPI_Info.
        let fapl_null_info =
            unsafe { FileAccess::build().mpio(dup_comm, mpi.info_null) }.finish().unwrap();
        assert!(fapl_null_info.is_mpio_driver().unwrap());
        fapl_null_info.verify_mpio_driver().unwrap();
        assert!(matches!(fapl_null_info.get_driver().unwrap(), FileDriver::Mpio(None)));
        // Debug formatting must never call MPI_Comm_dup or deadlock on a single rank.
        if rank == 0 {
            let dbg = format!("{fapl_null_info:?}");
            assert!(dbg.contains("Mpio(None)"));
        }

        // Verify explicit collective H5Pget_fapl_mpio getter returns owned handles we free.
        let (mut got_comm, mut got_info) =
            unsafe { fapl_null_info.get_mpio_handles(mpi.abi).unwrap() };
        assert_eq!(mpi.size(got_comm) as usize, size);
        mpi.comm_free(&mut got_comm);
        if got_info != mpi.info_null {
            mpi.info_free(&mut got_info);
        }

        let fapl = unsafe { FileAccess::build().mpio(dup_comm, custom_info) }.finish().unwrap();
        fapl.verify_mpio_driver().unwrap();

        // OpenMode::Append must be rejected on an MPIO FAPL before touching the filesystem.
        assert!(File::open_as_with_plists(&path, OpenMode::Append, &fapl, None).is_err());

        // Collective file create with pre-built FAPL.
        let file = File::open_as_with_plists(&path, OpenMode::Create, &fapl, None).unwrap();

        let dxpl_coll = DatasetTransfer::build().collective().finish().unwrap();
        assert_eq!(dxpl_coll.mpio_xfer_mode().unwrap(), MpioTransferMode::Collective);
        let dxpl_coll_snap = dxpl_coll.copy().unwrap();

        let dxpl_indep = DatasetTransfer::build().independent().finish().unwrap();
        assert_eq!(dxpl_indep.mpio_xfer_mode().unwrap(), MpioTransferMode::Independent);

        // 1. Collective write where rank 0 writes all rows and other ranks select 0 elements
        //    (testing empty hyperslab participation on rank > 0).
        let nrows = 4usize;
        let ncols = 3usize;
        let ds_hyper =
            file.new_dataset::<i32>().shape([nrows, ncols]).create("empty_hyper").unwrap();
        if rank == 0 {
            let data: Vec<i32> = (0..(nrows * ncols) as i32).collect();
            ds_hyper.as_writer().dxpl(&dxpl_coll).write_slice_raw(&data, s![0..nrows, ..]).unwrap();
        } else {
            ds_hyper
                .as_writer()
                .dxpl(&dxpl_coll)
                .write_slice_raw::<i32, _>(&[], s![0..0, ..])
                .unwrap();
        }

        // 2. Collective write where rank 0 writes and other ranks use an empty point selection.
        let ds_pts = file.new_dataset::<i32>().shape([nrows, ncols]).create("empty_pts").unwrap();
        if rank == 0 {
            let data: Vec<i32> = (100..100 + (nrows * ncols) as i32).collect();
            ds_pts.as_writer().dxpl(&dxpl_coll).write_slice_raw(&data, s![0..nrows, ..]).unwrap();
        } else {
            let empty_pts = Selection::from(Vec::<usize>::new());
            ds_pts.as_writer().dxpl(&dxpl_coll).write_slice_raw::<i32, _>(&[], empty_pts).unwrap();
        }

        // 3. Independent write where every rank writes its own row (modulo size).
        let ds_indep = file.new_dataset::<i32>().shape([size, 2]).create("indep").unwrap();
        let row_data = [rank as i32 * 10, rank as i32 * 10 + 1];
        ds_indep
            .as_writer()
            .dxpl(&dxpl_indep)
            .write_slice_raw(&row_data, s![rank..rank + 1, ..])
            .unwrap();

        // 4. Zero-extent dataset collective transfer (skips payload consistently on all ranks).
        let ds_zero = file.new_dataset::<i32>().shape([0, 4]).create("zero_extent").unwrap();
        ds_zero.as_writer().dxpl(&dxpl_coll).write_slice_raw::<i32, _>(&[], ..).unwrap();
        assert_eq!(
            ds_zero.as_reader().dxpl(&dxpl_coll).read_slice_into_raw(.., &mut [0i32; 0]).unwrap(),
            0
        );

        // 5. Chunked + shuffle + deflate collective write.
        let ds_chunked = file
            .new_dataset::<i32>()
            .shape([size * 4])
            .chunk([4])
            .shuffle()
            .deflate(3)
            .create("chunked_deflate")
            .unwrap();
        let local_chunk: Vec<i32> = (0..4).map(|j| (rank * 4 + j) as i32).collect();
        ds_chunked
            .as_writer()
            .dxpl(&dxpl_coll)
            .write_slice_raw(&local_chunk, rank * 4..(rank + 1) * 4)
            .unwrap();

        // Collective read back using dxpl_coll (and verify caller's dxpl_coll was not mutated).
        let mut read_chunk = vec![0i32; 4];
        assert_eq!(
            ds_chunked
                .as_reader()
                .dxpl(&dxpl_coll)
                .read_slice_into_raw(rank * 4..(rank + 1) * 4, &mut read_chunk)
                .unwrap(),
            4
        );
        assert_eq!(read_chunk, local_chunk);
        assert_eq!(dxpl_coll, dxpl_coll_snap);
        assert_eq!(dxpl_coll.mpio_xfer_mode().unwrap(), MpioTransferMode::Collective);

        // 6. transfer() shares the caller's list with HDF5, which records how the transfer was
        //    done; dxpl() (checked above) copies the list and leaves the caller's list untouched.
        let dxpl_direct = DatasetTransfer::build().collective().finish().unwrap();
        ds_chunked
            .as_writer()
            .transfer(&dxpl_direct)
            .write_slice_raw(&local_chunk, rank * 4..(rank + 1) * 4)
            .unwrap();
        // The exact mode (ChunkCollective vs ChunkIndependent) depends on how many ranks own
        // each chunk; either way HDF5 must have recorded something on the caller's list.
        assert_ne!(
            dxpl_direct.actual_io_mode().unwrap(),
            MpioActualTransferMode::NoCollective,
            "HDF5 must record the collective chunked transfer on the caller's list"
        );

        // A later dxpl() clears the direct flag: the list passed to dxpl() stays unmodified.
        let dxpl_after = DatasetTransfer::build().independent().finish().unwrap();
        let dxpl_after_snap = dxpl_after.copy().unwrap();
        ds_indep
            .as_writer()
            .transfer(&dxpl_direct)
            .dxpl(&dxpl_after)
            .write_slice_raw(&row_data, s![rank..rank + 1, ..])
            .unwrap();
        assert_eq!(dxpl_after, dxpl_after_snap);

        // An empty selection still takes part, which shows up in the transfer status too.
        let dxpl_empty = DatasetTransfer::build().collective().finish().unwrap();
        ds_chunked
            .as_writer()
            .transfer(&dxpl_empty)
            .write_slice_raw::<i32, _>(&[], rank * 4..rank * 4)
            .unwrap();
        assert!(
            dxpl_empty.actual_io_mode().unwrap() != MpioActualTransferMode::NoCollective
                || !dxpl_empty.no_collective_cause().unwrap().local.is_empty(),
            "an empty collective write must be recorded on the transfer list"
        );

        // 7. A contiguous collective write reports ContiguousCollective, an independent one
        //    NoCollective, and a fresh list neither.
        assert_eq!(
            DatasetTransfer::try_new().unwrap().actual_io_mode().unwrap(),
            MpioActualTransferMode::NoCollective
        );
        let ds_contig =
            file.new_dataset::<f64>().shape(size * 8).create("contig_collective").unwrap();
        let contig_data: Vec<f64> = (0..8).map(|j| (rank * 8 + j) as f64).collect();
        let dxpl_contig = DatasetTransfer::build().collective().finish().unwrap();
        ds_contig
            .as_writer()
            .transfer(&dxpl_contig)
            .write_slice_raw(&contig_data, rank * 8..(rank + 1) * 8)
            .unwrap();
        assert_eq!(
            dxpl_contig.actual_io_mode().unwrap(),
            MpioActualTransferMode::ContiguousCollective
        );

        let dxpl_indep_direct = DatasetTransfer::build().independent().finish().unwrap();
        ds_indep
            .as_writer()
            .transfer(&dxpl_indep_direct)
            .write_slice_raw(&row_data, s![rank..rank + 1, ..])
            .unwrap();
        assert_eq!(
            dxpl_indep_direct.actual_io_mode().unwrap(),
            MpioActualTransferMode::NoCollective
        );

        // Drop all derived handles before collective file close!
        drop(ds_hyper);
        drop(ds_pts);
        drop(ds_indep);
        drop(ds_zero);
        drop(ds_chunked);
        drop(ds_contig);
        file.close().unwrap();

        // Same-process coexistence: barrier, then reopen via serial SEC2 FAPL on rank 0 and verify!
        mpi.barrier(dup_comm);
        if rank == 0 {
            let serial_fapl = FileAccess::build().sec2().finish().unwrap();
            assert!(!serial_fapl.is_mpio_driver().unwrap());
            let ro = File::open_as_with_plists(&path, OpenMode::Read, &serial_fapl, None).unwrap();
            assert_eq!(
                ro.dataset("empty_hyper").unwrap().read_raw::<i32>().unwrap(),
                (0..(nrows * ncols) as i32).collect::<Vec<_>>()
            );
            assert_eq!(
                ro.dataset("empty_pts").unwrap().read_raw::<i32>().unwrap(),
                (100..100 + (nrows * ncols) as i32).collect::<Vec<_>>()
            );
            let want_indep: Vec<i32> =
                (0..size as i32).flat_map(|r| [r * 10, r * 10 + 1]).collect();
            assert_eq!(ro.dataset("indep").unwrap().read_raw::<i32>().unwrap(), want_indep);
            assert_eq!(
                ro.dataset("chunked_deflate").unwrap().read_raw::<i32>().unwrap(),
                (0..(size * 4) as i32).collect::<Vec<_>>()
            );
            ro.close().unwrap();
        }
        mpi.barrier(dup_comm);

        drop(dxpl_coll);
        drop(dxpl_coll_snap);
        drop(dxpl_indep);
        drop(fapl);
        drop(fapl_null_info);
        mpi.info_free(&mut custom_info);
        mpi.comm_free(&mut dup_comm);
    }
}
