use pyo3::ffi;
use pyo3::prelude::*;
use std::ffi::{c_int, c_void, CStr};

pub const K_DL_CUDA: i32 = 2;
pub const K_DL_UINT: u8 = 1;

static DLTENSOR_NAME: &[u8] = b"dltensor\0";

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

struct DlPackCtx {
    shape: [i64; 3],
    strides: [i64; 3],
    ptr: *mut c_void,
    free_fn: unsafe extern "C" fn(*mut c_void) -> c_int,
}

unsafe extern "C" fn dlpack_deleter(self_: *mut DLManagedTensor) {
    if self_.is_null() {
        return;
    }
    let ctx_ptr = (*self_).manager_ctx as *mut DlPackCtx;
    if !ctx_ptr.is_null() {
        let ctx = Box::from_raw(ctx_ptr);
        if !ctx.ptr.is_null() {
            let _ = (ctx.free_fn)(ctx.ptr);
        }
    }
    let _ = Box::from_raw(self_);
}

unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut ffi::PyObject) {
    let name_ptr = DLTENSOR_NAME.as_ptr() as *const std::ffi::c_char;
    // Only delete unconsumed capsules still named "dltensor".
    if ffi::PyCapsule_IsValid(capsule, name_ptr) != 0 {
        let ptr = ffi::PyCapsule_GetPointer(capsule, name_ptr) as *mut DLManagedTensor;
        if !ptr.is_null() {
            if let Some(del) = (*ptr).deleter {
                del(ptr);
            }
        }
    }
}

pub unsafe fn wrap_cuda_u8_hwc_dlpack(
    py: Python<'_>,
    ptr: *mut c_void,
    height: usize,
    width: usize,
    channels: usize,
    cuda_device_id: i32,
    free_fn: unsafe extern "C" fn(*mut c_void) -> c_int,
) -> PyResult<PyObject> {
    let shape = [height as i64, width as i64, channels as i64];
    let strides = [(width * channels) as i64, channels as i64, 1];
    let mut ctx = Box::new(DlPackCtx {
        shape,
        strides,
        ptr,
        free_fn,
    });
    let shape_ptr = ctx.shape.as_mut_ptr();
    let strides_ptr = ctx.strides.as_mut_ptr();
    let ctx_raw = Box::into_raw(ctx) as *mut c_void;

    let managed = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: ptr,
            device: DLDevice {
                device_type: K_DL_CUDA,
                device_id: cuda_device_id,
            },
            ndim: 3,
            dtype: DLDataType {
                code: K_DL_UINT,
                bits: 8,
                lanes: 1,
            },
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
        manager_ctx: ctx_raw,
        deleter: Some(dlpack_deleter),
    });
    let managed_raw = Box::into_raw(managed) as *mut c_void;

    let cname = CStr::from_bytes_with_nul(DLTENSOR_NAME).unwrap();
    let cap_ptr = ffi::PyCapsule_New(managed_raw, cname.as_ptr(), Some(dlpack_capsule_destructor));
    if cap_ptr.is_null() {
        dlpack_deleter(managed_raw as *mut DLManagedTensor);
        return Err(PyErr::fetch(py));
    }
    Ok(PyObject::from_owned_ptr(py, cap_ptr))
}
