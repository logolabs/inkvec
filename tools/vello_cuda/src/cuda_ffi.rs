use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr};
use std::ptr;
use std::sync::OnceLock;

pub type CudaStream = *mut c_void;
pub type CudaExternalMemory = *mut c_void;
pub type CudaExternalSemaphore = *mut c_void;

pub const CUDA_SUCCESS: c_int = 0;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_uint = 1;
pub const CUDA_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD: c_uint = 1;
pub const CUDA_EXTERNAL_MEMORY_DEDICATED: c_uint = 1;

#[repr(C)]
#[derive(Copy, Clone)]
pub union ExtMemHandleUnion {
    pub fd: c_int,
    pub win32: [*const c_void; 2],
    pub nvsci: *const c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalMemoryHandleDesc {
    pub handle_type: c_uint,
    pub handle: ExtMemHandleUnion,
    pub size: c_ulonglong,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalMemoryBufferDesc {
    pub offset: c_ulonglong,
    pub size: c_ulonglong,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union ExtSemHandleUnion {
    pub fd: c_int,
    pub win32: [*const c_void; 2],
    pub nvsci: *const c_void,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalSemaphoreHandleDesc {
    pub handle_type: c_uint,
    pub handle: ExtSemHandleUnion,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union NvSciSyncFenceUnion {
    pub fence: *mut c_void,
    pub reserved: c_ulonglong,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalSemaphoreSignalParamsInner {
    pub fence_value: c_ulonglong,
    pub nvsci: NvSciSyncFenceUnion,
    pub keyed_mutex_key: c_ulonglong,
    pub reserved: [c_uint; 12],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalSemaphoreSignalParams {
    pub params: CudaExternalSemaphoreSignalParamsInner,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalSemaphoreWaitKeyedMutex {
    pub key: c_ulonglong,
    pub timeout_ms: c_uint,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalSemaphoreWaitParamsInner {
    pub fence_value: c_ulonglong,
    pub nvsci: NvSciSyncFenceUnion,
    pub keyed_mutex: CudaExternalSemaphoreWaitKeyedMutex,
    pub reserved: [c_uint; 10],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct CudaExternalSemaphoreWaitParams {
    pub params: CudaExternalSemaphoreWaitParamsInner,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

pub struct CudaApi {
    cuda_set_device: unsafe extern "C" fn(c_int) -> c_int,
    cuda_get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    cuda_get_error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    cuda_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    cuda_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    cuda_malloc_async: Option<unsafe extern "C" fn(*mut *mut c_void, usize, CudaStream) -> c_int>,
    cuda_free_async: Option<unsafe extern "C" fn(*mut c_void, CudaStream) -> c_int>,
    cuda_memcpy_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, CudaStream) -> c_int,
    cuda_import_external_memory:
        unsafe extern "C" fn(*mut CudaExternalMemory, *const CudaExternalMemoryHandleDesc) -> c_int,
    cuda_destroy_external_memory: unsafe extern "C" fn(CudaExternalMemory) -> c_int,
    cuda_external_memory_get_mapped_buffer: unsafe extern "C" fn(
        *mut *mut c_void,
        CudaExternalMemory,
        *const CudaExternalMemoryBufferDesc,
    ) -> c_int,
    cuda_import_external_semaphore: unsafe extern "C" fn(
        *mut CudaExternalSemaphore,
        *const CudaExternalSemaphoreHandleDesc,
    ) -> c_int,
    cuda_destroy_external_semaphore: unsafe extern "C" fn(CudaExternalSemaphore) -> c_int,
    cuda_wait_external_semaphores_async: unsafe extern "C" fn(
        *const CudaExternalSemaphore,
        *const CudaExternalSemaphoreWaitParams,
        c_uint,
        CudaStream,
    ) -> c_int,
    cuda_signal_external_semaphores_async: unsafe extern "C" fn(
        *const CudaExternalSemaphore,
        *const CudaExternalSemaphoreSignalParams,
        c_uint,
        CudaStream,
    ) -> c_int,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

static CUDA_API: OnceLock<Result<CudaApi, String>> = OnceLock::new();

unsafe fn resolve_sym(lib: *mut c_void, name: &[u8]) -> Result<*mut c_void, String> {
    let c_name = CStr::from_bytes_with_nul(name).map_err(|e| e.to_string())?;
    let mut sym = libc::dlsym(libc::RTLD_DEFAULT, c_name.as_ptr());
    if sym.is_null() && !lib.is_null() {
        sym = libc::dlsym(lib, c_name.as_ptr());
    }
    if sym.is_null() {
        Err(format!("Failed to resolve CUDA symbol: {:?}", c_name))
    } else {
        Ok(sym)
    }
}

unsafe fn resolve_opt_sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
    let c_name = CStr::from_bytes_with_nul(name).unwrap();
    let mut sym = libc::dlsym(libc::RTLD_DEFAULT, c_name.as_ptr());
    if sym.is_null() && !lib.is_null() {
        sym = libc::dlsym(lib, c_name.as_ptr());
    }
    sym
}

pub fn api() -> Result<&'static CudaApi, String> {
    CUDA_API
        .get_or_init(|| unsafe {
            let mut lib = ptr::null_mut();
            let probe = libc::dlsym(
                libc::RTLD_DEFAULT,
                CStr::from_bytes_with_nul(b"cudaImportExternalMemory\0")
                    .unwrap()
                    .as_ptr(),
            );
            if probe.is_null() {
                for cand in [
                    b"libcudart.so\0".as_slice(),
                    b"libcudart.so.13\0".as_slice(),
                    b"libcudart.so.12\0".as_slice(),
                ] {
                    lib = libc::dlopen(cand.as_ptr() as *const c_char, libc::RTLD_LAZY | libc::RTLD_GLOBAL);
                    if !lib.is_null() {
                        break;
                    }
                }
            }

            let malloc_async_sym = resolve_opt_sym(lib, b"cudaMallocAsync\0");
            let free_async_sym = resolve_opt_sym(lib, b"cudaFreeAsync\0");

            Ok(CudaApi {
                cuda_set_device: std::mem::transmute(resolve_sym(lib, b"cudaSetDevice\0")?),
                cuda_get_device: std::mem::transmute(resolve_sym(lib, b"cudaGetDevice\0")?),
                cuda_get_error_string: std::mem::transmute(resolve_sym(lib, b"cudaGetErrorString\0")?),
                cuda_malloc: std::mem::transmute(resolve_sym(lib, b"cudaMalloc\0")?),
                cuda_free: std::mem::transmute(resolve_sym(lib, b"cudaFree\0")?),
                cuda_malloc_async: if malloc_async_sym.is_null() {
                    None
                } else {
                    Some(std::mem::transmute(malloc_async_sym))
                },
                cuda_free_async: if free_async_sym.is_null() {
                    None
                } else {
                    Some(std::mem::transmute(free_async_sym))
                },
                cuda_memcpy_async: std::mem::transmute(resolve_sym(lib, b"cudaMemcpyAsync\0")?),
                cuda_import_external_memory: std::mem::transmute(resolve_sym(
                    lib,
                    b"cudaImportExternalMemory\0",
                )?),
                cuda_destroy_external_memory: std::mem::transmute(resolve_sym(
                    lib,
                    b"cudaDestroyExternalMemory\0",
                )?),
                cuda_external_memory_get_mapped_buffer: std::mem::transmute(resolve_sym(
                    lib,
                    b"cudaExternalMemoryGetMappedBuffer\0",
                )?),
                cuda_import_external_semaphore: std::mem::transmute(resolve_sym(
                    lib,
                    b"cudaImportExternalSemaphore\0",
                )?),
                cuda_destroy_external_semaphore: std::mem::transmute(resolve_sym(
                    lib,
                    b"cudaDestroyExternalSemaphore\0",
                )?),
                cuda_wait_external_semaphores_async: std::mem::transmute(resolve_sym(
                    lib,
                    b"cudaWaitExternalSemaphoresAsync\0",
                )?),
                cuda_signal_external_semaphores_async: std::mem::transmute(resolve_sym(
                    lib,
                    b"cudaSignalExternalSemaphoresAsync\0",
                )?),
            })
        })
        .as_ref()
        .map_err(|e| e.clone())
}

impl CudaApi {
    pub fn check(&self, err: c_int, context: &str) -> Result<(), String> {
        if err == CUDA_SUCCESS {
            Ok(())
        } else {
            let msg = unsafe {
                let p = (self.cuda_get_error_string)(err);
                if p.is_null() {
                    "unknown CUDA error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            Err(format!("{context}: CUDA error {err} ({msg})"))
        }
    }

    pub fn set_device(&self, device_id: c_int) -> Result<(), String> {
        let err = unsafe { (self.cuda_set_device)(device_id) };
        self.check(err, "cudaSetDevice")
    }

    pub fn get_device(&self) -> Result<c_int, String> {
        let mut dev: c_int = 0;
        let err = unsafe { (self.cuda_get_device)(&mut dev) };
        self.check(err, "cudaGetDevice")?;
        Ok(dev)
    }

    pub unsafe fn import_external_memory(
        &self,
        fd: c_int,
        alloc_size: u64,
        buf_size: u64,
        dedicated: bool,
    ) -> Result<(CudaExternalMemory, *mut c_void), String> {
        let mut ext_mem: CudaExternalMemory = ptr::null_mut();
        let mut desc: CudaExternalMemoryHandleDesc = std::mem::zeroed();
        desc.handle_type = CUDA_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
        desc.handle.fd = fd;
        desc.size = alloc_size;
        desc.flags = if dedicated {
            CUDA_EXTERNAL_MEMORY_DEDICATED
        } else {
            0
        };
        let err = (self.cuda_import_external_memory)(&mut ext_mem, &desc);
        if err != CUDA_SUCCESS {
            libc::close(fd);
            return Err(self.check(err, "cudaImportExternalMemory").unwrap_err());
        }

        let mut dev_ptr: *mut c_void = ptr::null_mut();
        let mut buf_desc: CudaExternalMemoryBufferDesc = std::mem::zeroed();
        buf_desc.offset = 0;
        buf_desc.size = buf_size;
        buf_desc.flags = 0;
        let err2 = (self.cuda_external_memory_get_mapped_buffer)(&mut dev_ptr, ext_mem, &buf_desc);
        if err2 != CUDA_SUCCESS {
            let _ = (self.cuda_destroy_external_memory)(ext_mem);
            return Err(self
                .check(err2, "cudaExternalMemoryGetMappedBuffer")
                .unwrap_err());
        }
        Ok((ext_mem, dev_ptr))
    }

    pub unsafe fn destroy_external_memory(&self, mem: CudaExternalMemory) {
        if !mem.is_null() {
            let _ = (self.cuda_destroy_external_memory)(mem);
        }
    }

    pub unsafe fn import_external_semaphore(&self, fd: c_int) -> Result<CudaExternalSemaphore, String> {
        let mut ext_sem: CudaExternalSemaphore = ptr::null_mut();
        let mut desc: CudaExternalSemaphoreHandleDesc = std::mem::zeroed();
        desc.handle_type = CUDA_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD;
        desc.handle.fd = fd;
        desc.flags = 0;
        let err = (self.cuda_import_external_semaphore)(&mut ext_sem, &desc);
        if err != CUDA_SUCCESS {
            libc::close(fd);
            return Err(self
                .check(err, "cudaImportExternalSemaphore")
                .unwrap_err());
        }
        Ok(ext_sem)
    }

    pub unsafe fn destroy_external_semaphore(&self, sem: CudaExternalSemaphore) {
        if !sem.is_null() {
            let _ = (self.cuda_destroy_external_semaphore)(sem);
        }
    }

    pub unsafe fn wait_external_semaphore(
        &self,
        sem: CudaExternalSemaphore,
        stream: CudaStream,
    ) -> Result<(), String> {
        let params: CudaExternalSemaphoreWaitParams = std::mem::zeroed();
        let err = (self.cuda_wait_external_semaphores_async)(&sem, &params, 1, stream);
        self.check(err, "cudaWaitExternalSemaphoresAsync")
    }

    pub unsafe fn signal_external_semaphore(
        &self,
        sem: CudaExternalSemaphore,
        stream: CudaStream,
    ) -> Result<(), String> {
        let params: CudaExternalSemaphoreSignalParams = std::mem::zeroed();
        let err = (self.cuda_signal_external_semaphores_async)(&sem, &params, 1, stream);
        self.check(err, "cudaSignalExternalSemaphoresAsync")
    }

    pub unsafe fn memcpy_d2d_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        nbytes: usize,
        stream: CudaStream,
    ) -> Result<(), String> {
        let err = (self.cuda_memcpy_async)(dst, src, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream);
        self.check(err, "cudaMemcpyAsync(D2D)")
    }

    pub unsafe fn alloc_device_async(
        &self,
        nbytes: usize,
        stream: CudaStream,
    ) -> Result<(*mut c_void, unsafe extern "C" fn(*mut c_void) -> c_int), String> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if let Some(malloc_async) = self.cuda_malloc_async {
            let err = malloc_async(&mut ptr, nbytes, stream);
            if err == CUDA_SUCCESS {
                return Ok((ptr, self.cuda_free));
            }
        }
        let err = (self.cuda_malloc)(&mut ptr, nbytes);
        self.check(err, "cudaMalloc")?;
        Ok((ptr, self.cuda_free))
    }

    pub unsafe fn free_device_now(&self, ptr: *mut c_void) {
        if !ptr.is_null() {
            let _ = (self.cuda_free)(ptr);
        }
    }

    #[allow(dead_code)]
    pub unsafe fn free_device_async_fn(
        &self,
    ) -> Option<unsafe extern "C" fn(*mut c_void, CudaStream) -> c_int> {
        self.cuda_free_async
    }
}
